# SPDX-License-Identifier: Apache-2.0
import torch
from vllm_gaudi.utils import async_h2d_copy
from vllm_gaudi.v1.attention.backends.hpu_attn import HPUAttentionMetadataV1
from vllm_gaudi.v1.worker.kv_block_layout import pad_slot_cycle
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm_gaudi.v1._vendored.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm_gaudi.v1._vendored.spec_decode.eagle import EagleProposer
from vllm_gaudi.v1._vendored.spec_decode.metadata import SpecDecodeMetadata


class HpuEagleProposer(EagleProposer):

    def _ensure_compiled_decode_prep(self):
        if getattr(self, "_compiled_decode_prep_single", None) is not None:
            return
        def _prep_single(sampled_token_ids: torch.Tensor, position_ids: torch.Tensor, hidden_states: torch.Tensor):
            num_seqs, num_rows = sampled_token_ids.shape
            total_rows = num_seqs * num_rows
            device = sampled_token_ids.device
            num_valid = (sampled_token_ids != PLACEHOLDER_TOKEN_ID).sum(dim=1, dtype=torch.int32).clamp(min=1)
            rows = torch.arange(num_rows, dtype=torch.int32, device=device).view(1, -1)
            starts = torch.arange(num_seqs, dtype=torch.int32, device=device).view(-1, 1) * num_rows
            safe_idx = torch.where(
                rows < num_valid.view(-1, 1),
                starts + rows,
                torch.full_like(rows, total_rows - 1),
            ).flatten().to(torch.long)
            last_token_indices = (starts.view(-1) + num_valid - 1).to(torch.long)
            target_token_ids = sampled_token_ids.reshape(-1, 1).index_select(0, safe_idx)
            if position_ids.ndim == 2 and position_ids.shape[0] == 3 and position_ids.shape[1] != 1:
                target_positions = position_ids.index_select(1, safe_idx)
            else:
                target_positions = position_ids.index_select(0, safe_idx)
            target_hidden_states = hidden_states.index_select(0, safe_idx)
            if target_hidden_states.dim() == 2:
                target_hidden_states = target_hidden_states.unsqueeze(1)
            return target_token_ids, target_positions, target_hidden_states, last_token_indices

        if torch.device(self.device).type == "hpu" and not getattr(self.vllm_config.model_config, "enforce_eager", False):
            self._compiled_decode_prep_single = torch.compile(_prep_single, backend="hpu_backend", dynamic=False)
        else:
            self._compiled_decode_prep_single = _prep_single

    def prepare_decode_tensors(
        self,
        common_attn_metadata,
        spec_decode_metadata: SpecDecodeMetadata,
        sampled_token_ids: torch.Tensor,
        position_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        aux_hidden_states=None,
        use_aux_hidden_state_outputs: bool = False,
    ):
        """Fused single-graph decode input preparation for Eagle/MTP drafters."""
        if use_aux_hidden_state_outputs and aux_hidden_states is not None:
            if len(aux_hidden_states) == 1:
                self._ensure_compiled_decode_prep()
                t_ids, t_pos, t_hid, last_idx = self._compiled_decode_prep_single(
                    sampled_token_ids, position_ids, aux_hidden_states[0]
                )
                return common_attn_metadata, t_ids, t_pos, t_hid, last_idx
            common_attn_metadata, hidden_states_indices, last_token_indices = self.prepare_inputs(
                common_attn_metadata, spec_decode_metadata, sampled_token_ids
            )
            t_ids = sampled_token_ids.reshape(-1, 1)[hidden_states_indices]
            if position_ids.ndim == 2 and position_ids.shape[0] == 3 and position_ids.shape[1] != 1:
                t_pos = position_ids[:, hidden_states_indices]
            else:
                t_pos = position_ids[hidden_states_indices]
            t_hid = torch.cat([h[hidden_states_indices] for h in aux_hidden_states], dim=-1)
            if t_hid.dim() == 2:
                t_hid = t_hid.unsqueeze(1)
            return common_attn_metadata, t_ids, t_pos, t_hid, last_token_indices

        self._ensure_compiled_decode_prep()
        t_ids, t_pos, t_hid, last_idx = self._compiled_decode_prep_single(
            sampled_token_ids, position_ids, hidden_states
        )
        return common_attn_metadata, t_ids, t_pos, t_hid, last_idx

    def propose(
        self,
        # [virtual_batch_size, seq_len]
        target_token_ids,
        # [virtual_batch_size, seq_len]
        target_positions,
        # [virtual_batch_size, seq_len, hidden_size]
        target_hidden_states,
        # [batch_size]
        last_token_indices,
        common_attn_metadata,
        # [num_seq, total_blocks]
        block_table_cpu_tensor,
        model_runner,
        skip_extra_drafts: bool = False,
    ):
        # Fast fused single-graph path for Qwen4 MTP decode AND KV-only/last-token prefill.
        if getattr(model_runner, "is_qwen4", False):
            raw_mtp = (
                self.model.model
                if hasattr(self.model, "model") and hasattr(self.model.model, "propose_qwen4_decode_fused")
                else self.model
            )
            if not getattr(common_attn_metadata, "is_prompt", False):
                if hasattr(raw_mtp, "propose_qwen4_decode_fused"):
                    fused_out = raw_mtp.propose_qwen4_decode_fused(
                        target_token_ids=target_token_ids,
                        target_positions=target_positions,
                        target_hidden_states=target_hidden_states,
                        last_token_indices=last_token_indices,
                        common_attn_metadata=common_attn_metadata,
                        block_table_cpu_tensor=block_table_cpu_tensor,
                        model_runner=model_runner,
                        num_speculative_tokens=self.num_speculative_tokens,
                        max_model_len=self.max_model_len,
                        prepare_attn_metadata_fn=self.prepare_attn_metadata,
                        skip_extra_drafts=skip_extra_drafts,
                    )
                    if fused_out is not None:
                        return fused_out
            elif hasattr(raw_mtp, "forward_qwen4_prefill_fast"):
                prefill_fast = raw_mtp.forward_qwen4_prefill_fast(
                    input_ids=target_token_ids,
                    positions=target_positions,
                    hidden_states=target_hidden_states,
                    last_token_indices=last_token_indices,
                    attn_metadata=common_attn_metadata,
                    skip_extra_drafts=skip_extra_drafts,
                )
                if prefill_fast is not None:
                    sample_hidden_last, multi_hidden_last = prefill_fast
                    if skip_extra_drafts:
                        return torch.zeros(
                            (last_token_indices.shape[0], self.num_speculative_tokens),
                            dtype=torch.int64,
                            device=target_token_ids.device,
                        )
                    # Final prefill chunk: sample_hidden_last is already [B, H],
                    # multi_hidden_last is already [B, hc*H].
                    logits = self.model.compute_logits(sample_hidden_last)
                    if self.num_speculative_tokens == 1:
                        return logits.argmax(dim=-1).view(-1, 1)
                    num_prompt_toks = target_hidden_states.reshape(
                        -1, target_hidden_states.shape[-1]
                    ).shape[0]
                    if (
                        target_positions.ndim == 2
                        and target_positions.shape[0] == 3
                        and target_positions.shape[1] == num_prompt_toks
                    ):
                        target_positions_1d = target_positions[0].reshape(-1)
                    else:
                        target_positions_1d = target_positions.reshape(-1)
                    positions = target_positions_1d[last_token_indices]
                    hidden_states = multi_hidden_last
                    draft_token_ids = logits.argmax(dim=-1)
                    draft_token_ids_list = [draft_token_ids]
                    batch_size = last_token_indices.shape[0]
                    qsa_logical_pos = getattr(common_attn_metadata, "qsa_logical_positions", None)
                    last_idx_cpu = last_token_indices.cpu()
                    if qsa_logical_pos is not None:
                        positions_cpu = qsa_logical_pos.reshape(-1).cpu()[last_idx_cpu].to(torch.int64)
                    else:
                        positions_cpu = target_positions_1d.cpu()[last_idx_cpu].to(torch.int64)
                    draft_qsa_load = None
                    draft_qsa_scratch = None
                    drafter_inner = getattr(raw_mtp, "model", None)
                    scratch_base = int(getattr(drafter_inner, "_draft_ring_scratch_base", 0))
                    gid = int(getattr(drafter_inner, "_gdn_cache_group_id_cpu", 0))
                    if scratch_base > 0:
                        store_all = getattr(common_attn_metadata, "store_indices_tensor", None)
                        if store_all is not None:
                            st_g = store_all[gid] if store_all.ndim > 1 else store_all
                            if st_g.numel() >= batch_size:
                                draft_qsa_load = st_g[:batch_size].to(torch.int32)
                        if draft_qsa_load is not None:
                            draft_qsa_scratch = scratch_base + torch.arange(
                                batch_size, dtype=torch.int32, device=self.device
                            )
                    for token_index in range(self.num_speculative_tokens - 1):
                        input_ids = draft_token_ids_list[-1].int()
                        positions = positions + 1
                        exceeds_max_model_len = positions >= self.max_model_len
                        clamped_positions = torch.where(
                            exceeds_max_model_len, 0, positions
                        )
                        positions_cpu = positions_cpu + 1
                        step_qsa_load = (
                            (draft_qsa_load if token_index == 0 else draft_qsa_scratch)
                            if draft_qsa_scratch is not None
                            else None
                        )
                        attn_metadata = self.prepare_attn_metadata(
                            block_table_cpu_tensor,
                            positions_cpu,
                            model_runner,
                            load_indices_tensor=step_qsa_load,
                            store_indices_tensor=draft_qsa_scratch,
                        )
                        ret_step = self.model(
                            input_ids=input_ids.view(-1, 1),
                            positions=clamped_positions.view(-1, 1),
                            hidden_states=hidden_states,
                            inputs_embeds=None,
                            attn_metadata=attn_metadata,
                        )
                        last_h_step, hidden_states = ret_step
                        last_h_step = last_h_step.view(-1, last_h_step.shape[-1])
                        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
                        logits = self.model.compute_logits(last_h_step)
                        draft_token_ids_list.append(logits.argmax(dim=-1))
                    return torch.stack(draft_token_ids_list, dim=1)

        # For decode, the virtual batch_size is batch size * num_tokens
        # and the seq_len is always 1
        batch_size = last_token_indices.shape[0]

        if self.method == "eagle3":
            assert isinstance(self.model.model, Eagle3LlamaForCausalLM)
            target_hidden_states = \
                self.model.model.combine_hidden_states(
                    target_hidden_states)
            assert target_hidden_states.shape[-1] == self.hidden_size

        ret_hidden_states = self.model(
            input_ids=target_token_ids,
            positions=target_positions,
            hidden_states=target_hidden_states,
            inputs_embeds=None,
            attn_metadata=common_attn_metadata,
        )

        # All MTP related method names are now unified to "mtp".
        # Scheme A MTP models (e.g. Qwen4ExpMTP) emit a 2-tuple
        # (sample_hidden_states [T, H], multi_hidden [T, hc*H]).
        is_dual_stream = isinstance(ret_hidden_states, tuple)
        if is_dual_stream:
            last_hidden_states, hidden_states = ret_hidden_states
        elif self.method == "mtp":
            last_hidden_states = ret_hidden_states
            hidden_states = last_hidden_states
        else:
            last_hidden_states, hidden_states = ret_hidden_states
        last_hidden_states = last_hidden_states.view(-1, last_hidden_states.shape[-1])
        sample_hidden_states = last_hidden_states[last_token_indices]
        logits = self.model.compute_logits(sample_hidden_states)

        # Early exit if there is only one draft token to be generated, or if
        # this is a non-finishing prefill chunk whose drafts will be discarded
        # (step 0 above already populated the drafter's KV cache for the chunk).
        if self.num_speculative_tokens == 1:
            draft_token_ids = logits.argmax(dim=-1)
            return draft_token_ids.view(-1, 1)
        if skip_extra_drafts:
            draft_token_ids = logits.argmax(dim=-1)
            return draft_token_ids.view(-1, 1).expand(-1, self.num_speculative_tokens).contiguous()

        # Handle both 1D/2D [T, 1] positions and 3D MRoPE [3, T] positions.
        if (target_positions.ndim == 2 and target_positions.shape[0] == 3
                and target_positions.shape[1] == last_hidden_states.shape[0]):
            target_positions_1d = target_positions[0].reshape(-1)
        else:
            target_positions_1d = target_positions.reshape(-1)
        # [batch_size]
        positions = target_positions_1d[last_token_indices]
        if self.method == "mtp" and not is_dual_stream:
            hidden_states = target_hidden_states.view(-1, target_hidden_states.shape[-1])
        else:
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        # [batch_size, hidden_size]
        hidden_states = hidden_states[last_token_indices]

        # The first draft tokens
        draft_token_ids = logits.argmax(dim=-1)
        # Generate the remaining draft tokens.
        draft_token_ids_list = [draft_token_ids]

        # Positions used by prepare_attn_metadata needs to be cpu because
        # compile only mode for warmup will not do any real computations.
        # For MRoPE models with multimodal position deltas (Qwen4), use the
        # logical KV positions for block-table/slot indexing while advancing
        # RoPE positions separately.
        qsa_logical_pos = getattr(common_attn_metadata, "qsa_logical_positions", None)
        last_idx_cpu = last_token_indices.cpu()
        if qsa_logical_pos is not None:
            positions_cpu = qsa_logical_pos.reshape(-1).cpu()[last_idx_cpu].to(torch.int64)
        else:
            positions_cpu = target_positions_1d.cpu()[last_idx_cpu].to(torch.int64)

        # For Qwen4 MTP, track the QSA indexer ring buffer slot across multi-step
        # speculative drafts using dedicated scratch slots so unverified drafts
        # never overwrite committed prefix ring buffers.
        draft_qsa_load = None
        draft_qsa_scratch = None
        if getattr(model_runner, "is_qwen4", False):
            drafter_inner = getattr(self.model, "model", None)
            if hasattr(drafter_inner, "model"):
                drafter_inner = drafter_inner.model
            scratch_base = int(getattr(drafter_inner, "_draft_ring_scratch_base", 0))
            gid = int(getattr(drafter_inner, "_gdn_cache_group_id_cpu", 0))
            if scratch_base > 0:
                is_prompt_step = bool(getattr(common_attn_metadata, "is_prompt", False))
                spec_store = None if is_prompt_step else getattr(common_attn_metadata, "mamba_spec_store_indices", None)
                if spec_store is not None:
                    ss_g = spec_store[gid] if spec_store.ndim > 2 else spec_store  # [B, S]
                    ss_flat = ss_g.reshape(-1)
                    if ss_flat.numel() > 0:
                        draft_qsa_load = ss_flat.index_select(
                            0, last_token_indices.clamp(0, ss_flat.numel() - 1)
                        ).to(torch.int32)
                else:
                    store_all = getattr(common_attn_metadata, "store_indices_tensor", None)
                    if store_all is not None:
                        st_g = store_all[gid] if store_all.ndim > 1 else store_all
                        if st_g.numel() >= batch_size:
                            draft_qsa_load = st_g[:batch_size].to(torch.int32)
                if draft_qsa_load is not None:
                    draft_qsa_scratch = (
                        scratch_base + torch.arange(batch_size, dtype=torch.int32, device=self.device)
                    )

        # Decode 1 token each time
        for token_index in range(self.num_speculative_tokens - 1):
            # Update the inputs.
            # cast to int32 is crucial when eagle model is compiled.
            # tensor.argmax() returns int64 by default.
            # [batch_size]
            input_ids = draft_token_ids_list[-1].int()

            positions += 1
            exceeds_max_model_len = positions >= self.max_model_len
            clamped_positions = torch.where(exceeds_max_model_len, 0, positions)

            # Prepare the attn metadata
            positions_cpu += 1
            step_qsa_load = (
                (draft_qsa_load if token_index == 0 else draft_qsa_scratch)
                if draft_qsa_scratch is not None else None
            )
            attn_metadata = self.prepare_attn_metadata(
                block_table_cpu_tensor,
                positions_cpu,
                model_runner,
                load_indices_tensor=step_qsa_load,
                store_indices_tensor=draft_qsa_scratch,
            )

            # [batch_size, 1]
            input_ids = input_ids.view(-1, 1)
            # [batch_size, 1]
            input_positions = clamped_positions.view(-1, 1)
            # [batch_size, 1, hidden_size]
            input_hidden_states = hidden_states.view(-1, 1, hidden_states.shape[-1])
            inputs_embeds = None

            ret_hidden_states = self.model(
                input_ids=input_ids,
                positions=input_positions,
                hidden_states=input_hidden_states,
                inputs_embeds=inputs_embeds,
                attn_metadata=attn_metadata,
            )
            if isinstance(ret_hidden_states, tuple):
                last_hidden_states, hidden_states = ret_hidden_states
            elif self.method == "mtp":
                last_hidden_states = ret_hidden_states
                hidden_states = ret_hidden_states
            else:
                last_hidden_states, hidden_states = ret_hidden_states

            # The shape of the returned hidden_states and last_hidden_states:
            # [batch_size, 1, hidden_size]
            # viewed to: [batch_size, hidden_size]
            last_hidden_states = last_hidden_states.view(-1, last_hidden_states.shape[-1])
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

            hidden_states = hidden_states[:batch_size]
            logits = self.model.compute_logits(last_hidden_states[:batch_size])
            draft_token_ids = logits.argmax(dim=-1)
            draft_token_ids_list.append(draft_token_ids)

        # [batch_size, num_speculative_tokens]
        draft_token_ids = torch.stack(draft_token_ids_list, dim=1)
        return draft_token_ids

    def prepare_inputs(
        self,
        common_attn_metadata,
        spec_decode_metadata: SpecDecodeMetadata,
        # [batch_size, max_num_draft_tokens + 1] rejection sampler output
        sampled_token_ids: torch.Tensor,
    ):
        """Rows of the verified tokens that the drafter continues from.

        Request i owns rows [i * (K + 1), (i + 1) * (K + 1)) of the decode
        batch. Its valid rows hold the accepted drafts and the token after
        them, at least one; the others are -1. The drafter samples at the last
        valid row. Computed on the device from the rejection output, so it
        needs no host sync.
        """
        assert spec_decode_metadata is not None
        num_seqs, num_rows = sampled_token_ids.shape
        device = sampled_token_ids.device
        num_valid = (sampled_token_ids != PLACEHOLDER_TOKEN_ID).sum(dim=1, dtype=torch.int32).clamp(min=1)
        rows = torch.arange(num_rows, dtype=torch.int32, device=device).view(1, -1)
        starts = torch.arange(num_seqs, dtype=torch.int32, device=device).view(-1, 1) * num_rows
        hidden_states_indices = torch.where(rows < num_valid.view(-1, 1), starts + rows,
                                            torch.full_like(rows, -1)).flatten().to(torch.long)
        last_token_indices = (starts.view(-1) + num_valid - 1).to(torch.long)
        return common_attn_metadata, hidden_states_indices, last_token_indices

    def prepare_attn_metadata(
            self,
            # [num_seq, total_blocks]
            block_table_cpu_tensor,
            # CPU tensor: [batch_size]
            positions,
            model_runner,
            load_indices_tensor=None,
            store_indices_tensor=None):
        # Prepare attn metadata on CPU. (Improve for pure HPU based attn metadata preparation)
        block_size = model_runner.attn_block_size
        batch_size = positions.shape[0]
        exceeds_max_model_len = positions >= self.max_model_len
        clamped_positions = torch.where(exceeds_max_model_len, 0, positions)

        # Note: block_table_cpu_tensor doesn't include the padding
        # which might smaller than the (padded) batch_size
        num_seq = block_table_cpu_tensor.shape[0]

        # Prepare block tables list
        # block_tables_list is a nested list of shape [num_seq, num_blocks]
        # num_blocks should include the slots needed for the current token
        # positions are the context lengths, and we need +1 for num_blocks
        num_blocks = torch.ceil((positions + 1) / block_size).int()
        num_blocks = num_blocks[:num_seq].tolist()
        max_cols = block_table_cpu_tensor.shape[1]
        block_tables_list = []
        for i, n in enumerate(num_blocks):
            n_clamped = max(1, min(int(n), max_cols))
            seq_block_table = block_table_cpu_tensor[i, :n_clamped].tolist()
            assert len(seq_block_table) == n_clamped
            block_tables_list.append(seq_block_table)
        # Needs to be resolved by defragmenter
        block_tables_list = model_runner.defragmenter.resolve_all(block_tables_list)

        # Compute slot mapping in [batch_size, 1] shape
        clamped_positions = clamped_positions.view(-1, 1)
        block_numbers = (clamped_positions // block_size).clamp(0, max_cols - 1)

        # Limit with num_seq because block_table_cpu_tensor is in the shape [num_seq, x]
        block_numbers = block_numbers.to(torch.int64)[:num_seq]
        block_ids = torch.ones((batch_size, 1), dtype=torch.int32) * model_runner._PAD_BLOCK_ID
        block_ids[:num_seq] = block_table_cpu_tensor.gather(dim=1, index=block_numbers)
        # Needs to be resolved by defragmenter
        block_ids.apply_(model_runner.defragmenter.resolve)

        # Calculate the slot mapping and fill with padding
        slot_mapping = block_ids * block_size + clamped_positions % block_size
        # The pad row holds attn_block_size slots, which under virtual block
        # splitting is less than block_size: cycle within it.
        dummy_slots = pad_slot_cycle(model_runner._PAD_SLOT_ID, model_runner.attn_block_size)
        slot_mapping[num_seq:].apply_(lambda _, ds=dummy_slots: next(ds))
        # Slot mapping needs to be int64 (long) type
        slot_mapping = slot_mapping.to(torch.int64)

        is_qwen4 = bool(getattr(model_runner, "is_qwen4", False))
        if is_qwen4:
            # Qwen4 QSA layers use qsa_block_table + qsa_logical_positions and never read
            # dense paged-attn block_list / block_usage / block_groups.
            block_list_device = None
            block_usage_device = None
            block_groups_device = None
        else:
            block_list, block_groups, block_usage = \
                model_runner.get_habana_paged_attn_buffers(
                    block_tables_list,
                    slot_mapping.tolist(),
                    batch_size,
                    block_size=block_size,
                )

            block_list_device = async_h2d_copy(block_list, device=self.device)
            block_usage_device = async_h2d_copy(block_usage, device=self.device)
            block_groups_device = async_h2d_copy(block_groups, device=self.device)
        slot_mapping_device = async_h2d_copy(slot_mapping, device=self.device)

        qsa_block_table_device = None
        qsa_logical_positions_device = None
        qsa_max_active_blks_cpu = None
        if is_qwen4:
            qsa_blk_bucket = max(16, int(block_table_cpu_tensor.shape[1]))
            qsa_bt_cpu = torch.zeros((batch_size, qsa_blk_bucket), dtype=torch.int32)
            max_act = 1
            for row_i, bt in enumerate(block_tables_list[:batch_size]):
                if bt:
                    n_copy = min(len(bt), qsa_blk_bucket)
                    if n_copy > max_act:
                        max_act = n_copy
                    qsa_bt_cpu[row_i, :n_copy] = torch.tensor(
                        [max(0, int(b)) for b in bt[:n_copy]], dtype=torch.int32)
            qsa_pos_cpu = clamped_positions.to(torch.int32).clone()
            if num_seq < batch_size:
                qsa_pos_cpu[num_seq:] = -1
            qsa_block_table_device = async_h2d_copy(qsa_bt_cpu, dtype=torch.int32, device=self.device)
            qsa_logical_positions_device = async_h2d_copy(qsa_pos_cpu, dtype=torch.int32, device=self.device)
            qsa_max_active_blks_cpu = torch.tensor([max_act], dtype=torch.int32, device="cpu")

        common_attn_metadata = HPUAttentionMetadataV1.make_decode_metadata(
            block_list=block_list_device,
            block_usage=block_usage_device,
            block_groups=block_groups_device,
            input_positions=None,
            slot_mapping=slot_mapping_device,
            block_size=block_size,
            window_block_list=None,
            window_block_usage=None,
            window_block_groups=None,
            chunked_block_list=None,
            chunked_block_usage=None,
            chunked_block_groups=None,
            load_indices_tensor=load_indices_tensor,
            store_indices_tensor=store_indices_tensor,
            qsa_block_table=qsa_block_table_device,
            qsa_logical_positions=qsa_logical_positions_device,
            qsa_max_active_blks_cpu=qsa_max_active_blks_cpu,
        )

        return common_attn_metadata
