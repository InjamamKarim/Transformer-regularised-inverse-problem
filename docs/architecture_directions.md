# Architecture directions for transformer causality regularization

Ten directions for the next version of the dynamic-CT model. Each one is aimed at a bottleneck in the current pipeline, and each one is anchored in work from 2025–2026.

The small replica in this repository is the baseline these ideas start from. The paper-scale network is larger. Both share the same structure.

## Current architecture

`NextFramePredictor` in `src/model.py` is four stages in a row.

1. **Encoder.** Two `Conv3d` layers (kernel 3, padding 1) over the whole `(t, x, y)` volume. No spatial downsampling. The same kernel is applied at every location.
2. **Patch embedding.** A strided convolution. In the small replica the image is `32×32`, the patch size is 4, and the grid is `8×8`. The paper-scale network is `64×64` with a `16×16` patch grid. A learned future token is appended.
3. **Temporal mixer.** A causal transformer: width 128, 4 heads, 3 layers, feed-forward width `4×`, sliding window 3. The paper uses a wider, deeper stack (width 512, on the order of 6 layers). Causality is an additive mask: token `t` sees itself and a few past tokens only. Drop-in replacements already implemented in `src/backbones.py` are a 4-pass looped block, a 4-expert top-2 mixture, and a Llama-style selective state-space block.
4. **Decoder.** A UNETR-style chain: two stride-2 transposed convolutions, BatchNorm, ReLU, fixed skip links from the patch grid, and a sigmoid. The small replica goes `8×8 → 16×16 → 32×32`. The paper-scale decoder goes `16×16 → 32×32 → 64×64`.

Two copies are trained separately. The refinement network maps the first two Landweber frames toward the phantom. The prediction network rolls the sequence forward. L1-FISTA then uses the network output as a prior and is not inside the network.

On the 20-epoch Colab comparison (`outputs/comparison_epoch20.txt`), MoE was the only backbone whose last-frame L1-TCR was clearly above Landweber (22.56 dB / SSIM 0.421 against Landweber at 20.18 dB / 0.335). The state-space block was second. The plain transformer and the plain looped block fitted the training loss and still emitted a blank prior, because they had only been trained on the refinement network’s output while test-time rollout and FISTA feed reconstructions. Prediction training now mixes those reconstruction inputs in (`src/train.py`).

## Three bottlenecks

**Autoregressive error accumulation.** Frame `t` is predicted from frames before `t`. A mistake in one frame is part of the input to the next, so the prior drifts. L1-FISTA can correct a prior that is still close to the object. It cannot recover a blank one: the penalty search then picks the smallest weight and the solve falls back to Landweber.

**Space and time are factored apart.** The encoder mixes a local `(t, x, y)` neighborhood with a fixed kernel. The transformer then attends only along time, at a frozen patch index. A structure that moves between frames is no longer the same token, and neither stage is built to follow it.

**The decoder upsamples on a fixed grid.** Transposed convolution does not know where an edge should stay sharp, where motion blur belongs, or which encoder location still matches the anatomy after it has moved. Skip connections assume that match.

## Idea 1. Deformable attention in the encoder

**Bottleneck.** The 3D CNN aggregates the same neighborhood at every voxel. Motion does not change the kernel.

**Proposal.** Keep patch embedding and the causal temporal mixer. Replace the spatial part of the encoder with deformable attention. Each query predicts a small set of offsets `Δp` and samples keys and values only at those content-dependent locations, not on a regular grid. In dynamic CT the offsets can point at the organ or lesion in the previous frame instead of convolving the empty space it has left.

**Evidence.** PIDA-Net uses prior-image-guided deformable attention for 4D-CBCT, aimed at streak artifacts and noise from respiratory-phase undersampling. DIFA uses deformable inter-frame attention for dynamic medical interpolation and models non-rigid trajectories explicitly. It outperforms standard interpolation on cardiac cine MRI and dynamic lung CT.

**Change.** Remove the `Conv3d` encoder. Hand spatial relationships between patches to a deformable spatial-attention module. Time stays in the causal transformer. Spatial modeling changes from a fixed receptive field to sparse, motion-aware sampling.

## Idea 2. One deformable attention over space and time

**Bottleneck.** Idea 1 still splits the problem. The spatial module does not know that the object is moving. The temporal module does not know what the object looks like. A displacement in dynamic CT is one event in `(t, x, y)`, not two separate events.

**Proposal.** One attention module predicts spatial offsets `Δx`, `Δy` and a temporal offset `Δt` together. A query looks up “which place, in which earlier frame,” instead of attending only along time at a fixed patch and only across space inside one frame. The temporal offset is still masked so frame `t` cannot read frames after `t`.

**Evidence.** Dense spatio-temporal deformable attention is used in video snapshot compressive imaging to capture local deformation and longer temporal dependence in one operator. A spatio-temporal deformable transformer for low-dose CT lung-cancer risk prediction makes the same point: attention is no longer restricted to tokens that share a spatial index across time.

**Change.** Replace the two-stage “3D CNN, then temporal transformer” with one causal spatio-temporal deformable block. The offset network is shared. This is the direct answer to the space/time split.

## Idea 3. A looped temporal block, with a variable number of passes

**Bottleneck.** The temporal stack is a fixed number of independently parameterized layers (about 6 in the paper, 3 in the replica). Next-frame prediction is closer to repeating one extrapolation step than to applying six unrelated maps. A fixed depth also cannot spend more computation on a frame whose rollout is already drifting.

**Proposal.** Tie the weights of one block and apply it `R` times, feeding the output back in. One shared block repeated several times can match a deep untied stack in accuracy, at a fraction of the stored parameters. The loop count can differ between training and inference: fewer passes while learning, more passes when the prediction is uncertain.

**Evidence.** Looped transformers show that recurrence can stand in for depth. reViT shows a single looped vision block, with depth-programmed expert mixing, matching full-depth encoders at roughly 70% fewer stored parameters, and the same checkpoint can be run at several depths.

**Change.** Replace the independent temporal layers with one or two looped blocks. Train with a random depth, for example 2 to 4 passes. At inference, increase the number of passes when the prediction is uncertain. Each extra pass is a chance to correct the previous guess, which is the loop’s answer to error accumulation.

**What the replica already showed.** `src/backbones.py` has a 4-pass tied block. On the 20-epoch run it had the lowest refinement loss and the worst rollout (last-frame PSNR 3.84). A plain tied residual is not this idea. The missing pieces are depth-dependent behavior (Idea 4), a loop count chosen from uncertainty, and training on reconstruction inputs rather than only on the refiner output. The current loop also adds the original tokens back after each pass so the observed frames are not overwritten. That is a small stability fix, not iterative refinement.

## Idea 4. Depth-programmed experts inside the loop

**Bottleneck.** A purely tied block is asked to do different jobs on different passes: coarse motion, then detail, then a consistency check. One feed-forward map is a poor fit to all three.

**Proposal.** Keep the loop. Replace the feed-forward layer with a small bank of experts mixed by a continuous depth coordinate, as in reViT. Pass 1 and pass 3 then use different mixtures without storing a full layer per pass. A second, separate use of experts is spatial: route by motion pattern (rigid shift, non-rigid deformation, local change) rather than by loop index.

**Evidence.** reViT programs a shared expert bank by normalized depth. DaPT uses prompt-guided mixture-of-experts routing for unified medical image restoration, sending tokens to specialized modules without paying for every expert. FA-MoE routes in the frequency domain and separates coarse structure from fine detail, with an explicit quality-versus-compute tradeoff.

**Change.** In the looped temporal block, use a depth-programmed expert bank for the feed-forward layer. In the spatio-temporal deformable block of Idea 2, route offset patterns to different experts. Heterogeneous motion then does not have to share one feed-forward map.

**What the replica already showed.** The current MoE keeps ordinary causal attention and replaces only the feed-forward layer with 4 experts, top-2, plus a load-balance penalty. It was the best of the four 20-epoch runs. It is not depth-programmed, and it is not routed by motion type. Idea 4 is that MoE placed inside a loop, with the mixture depending on the pass index.

## Idea 5. Decode with an implicit representation or a hash grid

**Bottleneck.** The UNETR decoder upsamples by transposed convolution on a fixed factor of 2. The interpolation does not depend on whether the pixel is an edge, a smooth region, or motion blur. Time is also stuck on the measured frame grid.

**Proposal.** Represent the frame as a continuous function of coordinates. A small MLP, or a hash grid plus an MLP, is queried at any `(x, y)` and, if desired, any `t`. Resolution is no longer the upsampling factor of the deconvolution chain. Intermediate times can be rendered without inventing a new discrete frame.

**Evidence.** STNF4D (AAAI 2025) represents 4D scenes with four orthogonal volumes and hash grids. An ST-Former selects hash-grid features that depend on space and time, and the paper reports a gain on dynamic CT. TG-Field uses a geometry-aware Gaussian deformation field and reports state-of-the-art sparse-view dynamic CT. LSTT first tokenizes projections with a VQ-VAE, runs a temporal transformer in that latent space, and decodes displacement fields instead of compensating motion in pixel space.

**Change.** Keep the temporal prediction, but stop decoding it as `T+1` feature maps on a fixed grid. Predict the hash-grid features, or a latent code that selects them. A coordinate MLP renders the image at the query locations. Upsampling becomes evaluation of a learned continuous function.

## Idea 6. Predict the next latent code, not the next image

**Bottleneck.** Temporal attention already runs on patch tokens, but the loss and the variational solve live in image space. Most pixels are static background. The few degrees of freedom that matter are anatomical displacements, and they are a small part of an `H×W` target. Capacity goes into memorizing the background.

**Proposal.** Compress each frame with a small VQ-VAE or autoencoder. Run the causal predictor on that short discrete sequence. Decode only when an image is required. A deviation in a low-dimensional code does not amplify the way a pixel error does when it is fed back as the next frame.

**Evidence.** LSTT tokenizes CBCT projections into a latent space, models motion with a temporal transformer there, and decodes displacement fields.

**Change.** The refinement and prediction targets become the next latent code. Data consistency is applied by decoding differentiably and comparing with the sinogram, or by solving the variational problem in the decoded image and passing the gradient back to the code. This pairs directly with Idea 5: the code can be the hash-grid parameters or the INR conditioning vector.

## Idea 7. Predict a distribution with diffusion or flow matching

**Bottleneck.** The predictor emits one image `p_t`. The variational problem then penalizes distance to that point. Breathing depth and sudden motion are not determined by the past frames. The point estimate is an average, so edges blur, and the L1 penalty pulls the reconstruction toward that average motion.

**Proposal.** Condition a diffusion model, or a flow-matching model, on the latent state of the past frames, and sample several plausible next frames. The prior in the variational problem becomes a set of samples, or the diffusion score, instead of one image. Where the future is ambiguous, several modes stay available and the measurements choose among them.

**Evidence.** Diffusion models are already used for 4D-CBCT with motion compensation. Starformer combines a transformer with diffusion for CT denoising.

**Change.** Replace the deterministic prediction network with a conditional diffusion transformer. Draw `K` next-frame samples. The L1 penalty can use a weighted combination of those samples, or the solve can follow the diffusion score as a regularization gradient. The outer TCR loop is unchanged: predict a belief about the frame, then enforce the sinogram. The belief is a distribution rather than a point.

## Idea 8. Unroll the variational solve and tie its weights

**Bottleneck.** Prediction and correction are separate. The network is trained, then frozen, then FISTA runs for a fixed iteration budget. The predictor never sees how its output will be corrected, which is the mismatch behind the blank priors in the 20-epoch transformer and looped runs. Feeding Landweber into the predictor at training time reduces that gap. It does not remove it, because the correction is still outside the backward pass.

**Proposal.** Write each FISTA-style iteration as a layer: a parameter-free data-consistency gradient, then a learned proximal map. Tie the proximal map across iterations, and condition it on the current transformer prediction and on the iteration index. A full unroll with untied weights, as in UAR, multiplies the parameter count by the iteration count. Tying the proximal map avoids that.

**Evidence.** UAR unrolls the reconstruction with independent CNN layers per iteration. PAUM embeds the CT forward model inside an unrolled sparse-view solver and uses deformable convolution for a spatially adaptive regularizer. That combination, unroll plus physics plus an adaptive spatial operator, is already used for CT.

**Change.** Turn the L1 solve into a looped block. Each pass applies the data-consistency step, the shared proximal map, and an injection of the current prediction `p_t`. Train the predictor and the unroll together. The number of passes can follow the same schedule as Idea 3.

## Idea 9. A selective state-space temporal mixer

**Bottleneck.** Causal self-attention over the growing history costs `O(T²)` per new frame. TCR’s context is “everything reconstructed so far,” so a longer acquisition pays a quadratic price. At the small replica’s `T = 6` this cost is irrelevant. It matters if the sequence length moves toward a real dynamic scan.

**Proposal.** Replace temporal self-attention with a selective state-space layer (Mamba / S6). The recurrence is causal by construction: the state `h_t` is a function of `h_{t-1}` and the current frame, so each new frame is `O(1)` in the history length rather than a fresh pass over all past tokens. Input-dependent selection keeps the long-range capacity that a fixed linear recurrence would lose.

**Evidence.** Hybrid transformer, Mamba, and mixture-of-experts networks are already used for deformable multimodal 3D medical registration.

**Change.** Swap the causal temporal stack for causal Mamba blocks. Keep a short sliding-window attention beside the state update if a frame still needs an explicit comparison with one or two predecessors. Pure state-space mixing does not form pairwise scores. Precise temporal alignment may need that local attention.

**What the replica already showed.** `LlamaSSMStack` is a pure-PyTorch selective scan with RMSNorm and SwiGLU, state size 16, and the same window of 3. It was second to MoE (last-frame L1-TCR 21.94 dB / SSIM 0.369) and its rollout did not collapse. Idea 9 is that block taken seriously for long `T`, plus an optional local attention path. It is not a reason to expect a gain at `T = 6`.

## Idea 10. Decode from a latent pyramid with deformable cross-attention

**Bottleneck.** The UNETR skips assume that an encoder feature and the decoder pixel at the same index are the same piece of anatomy. After motion, they are not. Ideas 1 and 2 also remove the 3D CNN, so those skip tensors disappear.

**Proposal.** The encoder, or the looped deformable block, emits a pyramid: coarse semantics and finer detail. The decoder starts at the coarsest level. At each finer level, deformable cross-attention queries the pyramid. The query is the current decoding location. Offsets let it read the detail from where the anatomy moved, instead of concatenating the feature that happens to share its index.

**Evidence.** DIFA’s bilateral flow-fusion module is a multi-scale pyramid with cross-attention warping. Spatio-temporal deformable video reconstruction uses the same pattern: deformation-aware lookup plus a global temporal path.

**Change.** Remove the UNETR skip concatenation. Build the pyramid from hierarchical patch sizes or from successive loop passes. Decode coarse to fine with deformable cross-attention. This removes the motion-misaligned skips and uses the same offset mechanism as Ideas 1 and 2.

## How the ideas relate

| Idea | Bottleneck | What is replaced | Anchors |
| --- | --- | --- | --- |
| 1. Deformable spatial attention | Fixed CNN receptive field | 3D CNN encoder | PIDA-Net, DIFA |
| 2. Unified spatio-temporal deformable attention | Space/time split | Two-stage encoder plus temporal transformer | ST deformable transformer, video SCI |
| 3. Looped temporal block | Fixed depth and error accumulation | Independent temporal layers | Looped transformers, reViT |
| 4. Depth-programmed experts | One block, several jobs | Tied feed-forward layer | reViT, DaPT, FA-MoE |
| 5. INR or hash-grid decoder | Fixed deconvolution | UNETR upsampling chain | STNF4D, TG-Field |
| 6. Latent-code prediction | Image-sized targets | Image-space temporal loss | LSTT |
| 7. Diffusion or flow matching | Blurred point estimate | Deterministic prediction head | 4D-CBCT diffusion, Starformer |
| 8. Looped unroll | Predictor blind to the solve | FISTA outside the network | UAR, PAUM |
| 9. Selective state-space time | Quadratic history | Causal self-attention | Mamba hybrids in registration |
| 10. Deformable pyramid decoder | Skips that ignore motion | UNETR skip concatenation | DIFA bilateral flow fusion |

Ideas 1, 2, and 10 are one spatial story: sample where the anatomy is, not on a fixed grid, including inside the decoder. Ideas 3, 4, and 8 are one iteration story: repeat a tied block, let the pass index change the experts, and put the data-consistency step in that loop. Ideas 5 and 6 move the predicted object from a pixel grid to a code that a continuous decoder reads. Idea 7 changes what “a prediction” is. Idea 9 changes the cost of a long history.

## Where to start

The smallest architecture that answers the three bottlenecks together is Ideas 2, 3, and 5.

- Idea 2 removes the split between a 3D CNN and a temporal transformer.
- Idea 3 removes the fixed stack of independent layers.
- Idea 5 removes the fixed deconvolution chain.

The forward pass becomes: frames, then patches, then one causal spatio-temporal deformable loop, then a hash-grid or INR decode. That is two learned modules instead of encoder, temporal stack, and UNETR decoder.

Do not implement Idea 3 as another plain weight-tied transformer. That version already lost the 20-epoch comparison. Pair the loop with Idea 4’s depth-programmed experts, and keep the MoE result as the number to beat (last frame 22.56 dB / SSIM 0.421 on the small test split). Idea 9 is worth keeping as the long-sequence control, not as the first rebuild: at `T = 6` its cost advantage does not appear, and the existing state-space block is already the second-best prior.
