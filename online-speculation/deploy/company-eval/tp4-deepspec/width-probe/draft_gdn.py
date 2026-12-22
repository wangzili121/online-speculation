"""Stable explicit draft-only GDN reference for changing Transformers cache APIs."""
import torch
from torch.nn import functional as F


def draft_gdn_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    assert cache_params is not None and attention_mask is None and not kwargs
    batch,length,_=hidden_states.shape
    row=cache_params.layers[self.layer_idx]
    raw=self.in_proj_qkv(hidden_states).transpose(1,2)
    z=self.in_proj_z(hidden_states).reshape(batch,length,-1,self.head_v_dim)
    beta=self.in_proj_b(hidden_states).sigmoid()
    a=self.in_proj_a(hidden_states)
    # A committed convolution state ends in the kernel's three preceding
    # inputs. Supply those inputs to the same frozen short-convolution op.
    tail=row.conv_states[0][...,-(self.conv_kernel_size-1):]
    raw=torch.cat((tail,raw),dim=-1)
    # Depthwise causal convolution computed explicitly on the same BF16 inputs
    # with FP32 accumulation. No dependency on a version-specific _C_ascend op.
    conv=raw.float().unfold(-1,self.conv_kernel_size,1)
    conv=(conv*self.conv1d.weight[:,0].float()[None,:,None,:]).sum(-1)
    if self.conv1d.bias is not None:
        conv=conv+self.conv1d.bias.float()[None,:,None]
    mixed=F.silu(conv).to(raw.dtype).transpose(1,2)
    q,k,v=torch.split(mixed,[self.key_dim,self.key_dim,self.value_dim],dim=-1)
    q=q.reshape(batch,length,-1,self.head_k_dim);k=k.reshape(batch,length,-1,self.head_k_dim);v=v.reshape(batch,length,-1,self.head_v_dim)
    groups=self.num_v_heads//self.num_k_heads
    if groups>1:q=q.repeat_interleave(groups,dim=2);k=k.repeat_interleave(groups,dim=2)
    g=-self.A_log.float().exp()*F.softplus(a.float()+self.dt_bias)
    # This quality-only reference uses the explicit FP32 recurrent equation,
    # avoiding the mutable per-row native checkpoint kernel and its numerical
    # repeatability differences. Each arm starts from the same committed state.
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
    result,_=torch_recurrent_gated_delta_rule(q,k,v,g=g,beta=beta,initial_state=row.recurrent_states[0],
                                      output_final_state=False,use_qk_l2norm_in_kernel=True)
    # Draft state is disposable. The target's original KV/GDN states were
    # copied into this per-proposal scratch history before this call.
    result=self.norm(result.reshape(-1,self.head_v_dim),z.reshape(-1,self.head_v_dim))
    return self.out_proj(result.reshape(batch,length,-1))
