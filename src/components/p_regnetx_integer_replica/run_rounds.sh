#!/usr/bin/env bash
# The rounds of the search over the training recipe that follow run_ablations.sh (round 1). Each round is two queues
# of single-GPU jobs, one per GPU; a round is chosen from the held-out loss of the rounds before it, and the choice
# is recorded in the comment of the round.
#
#   run_rounds.sh <round> <data root> <output root>
#
# Writes <output root>/round<round>/<run>/{log.jsonl,stdout.log,checkpoint.pt,config.json}. A finished run is
# skipped. A queue stops at its first failure and reports it. summarize_ablations.py tabulates a round.
set -euo pipefail

if [ $# -ne 3 ]; then
    echo "usage: $0 <round> <data root> <output root>" >&2
    exit 2
fi
round=$1
data=$(realpath "$2")
mkdir -p "$3/round$round"
out=$(realpath "$3/round$round")
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-$here/../../../.venv/bin/python}
export CUDA_LAUNCH_BLOCKING=0

run() {  # run <gpu> <name> <steps> <arguments of pretrain.py ...>
    local gpu=$1 name=$2 steps=$3
    shift 3
    if [ -f "$out/$name/checkpoint.pt" ] && grep -q "\"split\": \"eval\".*\"step\": $steps," "$out/$name/log.jsonl"; then
        echo "skip $name"
        return 0
    fi
    while pgrep -f "pretrain.py .*--gpu $gpu " > /dev/null; do sleep 15; done  # the card is still in use
    rm -rf "$out/$name"
    mkdir -p "$out/$name"
    echo "start $name on GPU $gpu"
    (cd "$here" && "$python" pretrain.py --data "$data" --out "$out/$name" --gpu "$gpu" --batch 6 --steps "$steps" \
        --eval-every $((steps / 10)) "$@") > "$out/$name/stdout.log" 2>&1 \
        || { echo "FAILED $name, see $out/$name/stdout.log" >&2; return 1; }
    echo "done $name"
}

both() {  # both <queue on GPU 0> <queue on GPU 1>: two shell functions run side by side
    local status=0
    "$1" & local first=$!
    "$2" & local second=$!
    wait $first || status=1
    wait $second || status=1
    return $status
}

case $round in
2)  # Round 1: DyT per block is the best and stable (gradient norm about 1); weight standardization diverges after
    # step 750 with the gradient norm growing to 45. Round 2 repeats DyT per block on the fixed held-out set with an
    # average of the parameters, and tries adaptive gradient clipping on weight standardization.
    q0() { run 0 dyt_block_ema 1500 --norm dyt_block --ema 0.999; }
    q1() { run 1 nf_agc_ema 1500 --norm nf --agc 0.01 --ema 0.999; }
    ;;
3)  # Round 2: adaptive gradient clipping does not keep weight standardization from diverging (held-out loss 1.99
    # at step 750, 5.08 at step 1500, the residual standard deviation falling to 0.45); it is dropped. DyT per block
    # reaches 1.36 and still falls when the cosine schedule ends; the average of the parameters lags the raw
    # parameters at this length. Round 3 varies the step size of DyT per block: a larger learning rate, and a looser
    # bound on the gradient norm (the norm sits at 1.3 against the bound of 1).
    q0() { run 0 dyt_block_lr1e-3 1500 --norm dyt_block --lr 1e-3; }
    q1() { run 1 dyt_block_clip5 1500 --norm dyt_block --clip 5; }
    ;;
4)  # Round 3: the bound on the gradient norm does not matter (1.355 against 1.364). The learning rate does: 1e-3
    # reaches 1.121 at step 1200 against 1.364 at 3e-4, with a noisier curve, and the training loss falls to 0.63, so
    # that a gap to the held-out loss opens on 21 training videos. Round 4 keeps 1e-3 and tries a still larger
    # learning rate and a batch of 12 clips, which gradient checkpointing leaves room for (5 GiB at 6 clips).
    q0() { run 0 dyt_block_lr2e-3 1500 --norm dyt_block --lr 2e-3; }
    q1() { run 1 dyt_block_lr1e-3_b12 1500 --norm dyt_block --lr 1e-3 --batch 12; }
    ;;
5)  # Round 4: learning rate 2e-3 and a batch of 12 at 1e-3 both reach 1.036, against 1.121 for 1e-3 at a batch of
    # 6; all three rise again in the second half while the training loss falls to 0.55, the gap of a small training
    # set. Round 5, on GPU 1 while the second dataset is converted on GPU 0: 4 local views in place of 8 in training
    # (the held-out loss is always computed with 8), which shortens a step.
    q0() { :; }
    q1() { run 1 dyt_block_lr1e-3_views4 1500 --norm dyt_block --lr 1e-3 --views 4; }
    ;;
7)  # Round 6, with EPIC-KITCHENS added: the training loss (0.75) and the held-out loss (0.73 and 0.80) meet, the
    # curves are smooth and still fall at the last step; the horizontal flip changes nothing. diagnose.py on the
    # reference run: effective rank 6 of 256, the first principal axis holds 31 % of the variance; SVReg with random
    # directions bounds only the mean variance. Round 7: the reference at twice the steps, and the hinge along the
    # principal axes (--spectral) at the same steps as round 6.
    q0() { run 0 reference_3000 3000 --norm dyt_block --lr 1e-3 --views 4; }
    q1() { run 1 spectral10 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 10; }
    ;;
8)  # diagnose.py on round 6: the pooled states of two clips have cosine 0.998 and the differences between clips are
    # 0.2 % of the variance of the state. The double centring takes the mean of a frame out of SVReg, so a constant
    # pooled state costs nothing. Round 8, both with the hinge along the principal axes: a variance hinge on the pooled
    # state of the clips over a bank of earlier clips, and SVReg without the second centring.
    q0() { run 0 spectral10_single_centring 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --single-centring; }
    q1() { run 1 spectral10_globalvar10 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --globalvar 10; }
    ;;
9)  # Round 7: the hinge along the principal axes raises the effective rank from 5 to 191 of 256; the reference loss,
    # 2.0 against 0.7, is no longer the quantity to minimize, since it rewards the collapse: flow 1.33 against 0.42,
    # dense 0.59 against 0.10. From here the held-out objective is loss + 10 * spectral, 2.43 against 9.6. Round 8:
    # neither the single centring nor the hinge on the pooled states moves the pooled states apart; the hinge on the
    # pooled states had its gradient divided by the size of the bank. Round 9: that hinge with the deviation taken
    # over the batch alone, and the round-7 configuration at twice the steps.
    q0() { run 0 spectral10_3000 3000 --norm dyt_block --lr 1e-3 --views 4 --spectral 10; }
    q1() { run 1 spectral10_globalvar10 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --globalvar 10; }
    ;;
10) # Round 8: SVReg without the second centring follows the round-7 run (2.02 and 2.12, rank 193). Round 9: the
    # hinge on the pooled states, weight 10, holds the share of the variance that lies between clips at 0.15 and 0.08
    # where it falls to 0.03 and 0.02 without it, but the scale of the state grows to 6.6, the flow term to 2.4 and
    # the rank stops at 83. Round 10: that hinge at weight 1, and the hinge along the principal axes at weight 3.
    q0() { run 0 spectral3 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 3; }
    q1() { run 1 spectral10_globalvar1 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --globalvar 1; }
    ;;
11) # Round 9: twice the steps take the round-7 configuration from 2.02 and 2.11 to 1.55 and 1.57 at step 2700,
    # rank 200, still falling; the share of gates at the bound gamma_max rises to 0.78. Round 10: the hinge on the
    # pooled states at weight 1 leaves the share between clips at 0.035 and 0.025 against 0.025 and 0.011 and costs
    # 0.4 of the reference loss; it is set aside. Round 11: gamma_max 0.97, a memory of 550 ms in place of 158 ms.
    q0() { :; }
    q1() { run 1 spectral10_gamma0.97 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --gamma-max 0.97; }
    ;;
12) # With objective = reference loss + 10 * spectral on the two held-out sets: round 7 (weight 10, 1500 steps) 2.43
    # and 2.46; round 9 (3000 steps) 1.88 and 1.91; round 10 (weight 3) 2.74 and 2.68 with rank 86, so weight 10
    # stays; round 11 (gamma_max 0.97) 2.34 and 2.36 with rank 200, so 0.97 is taken. Round 12: gamma_max 0.97 at
    # 6000 steps, and gamma_max 0.99 at 1500 steps.
    q0() { run 0 spectral10_gamma0.97_6000 6000 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --gamma-max 0.97; }
    q1() { run 1 spectral10_gamma0.99 1500 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --gamma-max 0.99; }
    ;;
13) # Round 12, objective on EPIC and Walking Tours: gamma_max 0.99 gives 2.33 and 2.31 against 2.34 and 2.36 of
    # 0.97, no difference, 0.97 stays; 6000 steps give 1.53 and 1.52, training and held-out values agree. Round 13:
    # a subset of Egocentric-100K (464 videos, 456 x 256 upsampled) as a third dataset, against the same recipe on
    # the two datasets, both at 3000 steps. The order of --datasets keeps the held-out clips of the first two.
    q0() { run 0 three_datasets 3000 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --gamma-max 0.97 \
        --datasets epic_kitchens_100 walking_tours egocentric_100k; }
    q1() { run 1 two_datasets 3000 --norm dyt_block --lr 1e-3 --views 4 --spectral 10 --gamma-max 0.97 \
        --datasets epic_kitchens_100 walking_tours; }
    ;;
14) # Round 13, objective on EPIC and Walking Tours at 3000 steps: two datasets 1.84 and 1.84, three datasets 1.89
    # and 1.89, clip_share unchanged (0.02 and 0.01): the Egocentric-100K subset brings nothing at equal steps, and
    # the two datasets stay. The learning rate 1e-3 was chosen in rounds 3 and 4 under the reference loss alone,
    # where the representation had rank 6; round 14 brackets it again under the objective.
    two="--datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr2e-3 3000 --norm dyt_block --lr 2e-3 --views 4 --spectral 10 --gamma-max 0.97 $two; }
    q1() { run 1 lr5e-4 3000 --norm dyt_block --lr 5e-4 --views 4 --spectral 10 --gamma-max 0.97 $two; }
    ;;
15) # Round 14, objective at 3000 steps: lr 5e-4 2.32 and 2.33, lr 1e-3 1.84 and 1.84 (round 13), lr 2e-3 1.56 and
    # 1.55, as good as lr 1e-3 at 6000 steps (1.53 and 1.52). The optimum is not bracketed from above yet. Round 15:
    # lr 4e-3 at 3000 steps, and lr 2e-3 at 6000 steps.
    two="--datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr2e-3_6000 6000 --norm dyt_block --lr 2e-3 --views 4 --spectral 10 --gamma-max 0.97 $two; }
    q1() { run 1 lr4e-3 3000 --norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 $two; }
    ;;
16) # Round 15, objective at 3000 steps: lr 4e-3 1.45 and 1.43 against 1.56 and 1.55 of lr 2e-3; still not bracketed.
    # Round 16: lr 8e-3 at 3000 steps, and lr 4e-3 at 6000 steps (waits for the card of the 6000 steps of round 15).
    two="--datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_6000 6000 --norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 $two; }
    q1() { run 1 lr8e-3 3000 --norm dyt_block --lr 8e-3 --views 4 --spectral 10 --gamma-max 0.97 $two; }
    ;;
17) # Round 16, objective at 3000 steps: lr 8e-3 1.48 and 1.48 against 1.45 and 1.43 of lr 4e-3, so lr 4e-3 stays.
    # Round 15, lr 2e-3 at 6000 steps: 1.32 and 1.30. clip_share falls as the optimisation improves (0.010 and 0.007
    # at lr 4e-3): the pooled cross-view term is satisfied by a pooled state that is the same for every clip, and
    # the double centring hides the frame mean from the variance terms. Round 17, on the card left free by the
    # 6000 steps of round 16: no pooled cross-view term in training, and single centring.
    two="--datasets epic_kitchens_100 walking_tours"
    q0() { :; }
    q1() { run 1 lr4e-3_nu0_single 3000 --norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 \
        --nu 0 --single-centring $two; }
    ;;
18) # Round 17, lr 4e-3 at 3000 steps without the pooled cross-view term and with single centring: clip_share 0.058
    # and 0.059 against 0.010 and 0.007, objective 1.63 and 1.56 against 1.45 and 1.43; the difference is the pooled
    # term itself (0.18 and 0.15 against 0.03 and 0.02), which is no longer trained. Round 18 separates the two
    # changes: single centring alone, and no pooled term alone (waits for the card of the 6000 steps of round 16).
    two="--datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_nu0 3000 --norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --nu 0 $two; }
    q1() { run 1 lr4e-3_single 3000 --norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 \
        --single-centring $two; }
    ;;
19) # Two transformer blocks between stage 4 and the head (8.7 M to 22.1 M parameters), on the recipe of round 15
    # (lr 4e-3, 3000 steps, objective 1.45 and 1.43): does attention over the whole frame change the objective or
    # clip_share?
    two="--datasets epic_kitchens_100 walking_tours"
    q0() { :; }
    q1() { run 1 lr4e-3_attention2 3000 --norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 \
        --attention 2 $two; }
    ;;
20) # Frozen reference encoders as the trunk (frozen_trunk.py), with a trained 1 x 1 head, on the recipe of round 15
    # (lr 4e-3, 3000 steps, objective 1.45 and 1.43, clip_share 0.010 and 0.007). What does a strong trunk reach
    # under this loss, and does clip_share fall with it too?
    frozen="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 frozen_dinov3_vitb16 3000 $frozen --trunk dinov3_vitb16 \
        && run 0 frozen_imagenet_regnetx 3000 $frozen --trunk imagenet_regnetx; }
    q1() { run 1 frozen_vjepa21_vitb 3000 $frozen --trunk vjepa21_vitb; }
    ;;
21) # Round 16, lr 4e-3 at 6000 steps: 1.29 and 1.29 (lr 2e-3: 1.32 and 1.30). Round 18, single centring alone:
    # 1.51 and 1.48, clip_share 0.015 and 0.010. Round 21: the width D of the latent. The comparison of round 1 was
    # made on a representation of rank 6 and tells nothing; with the hinge every principal axis has unit variance and
    # the terms are means over the channels, so the objective is on one scale across D.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_d128 3000 $base --width 128; }
    q1() { run 1 lr4e-3_d512 3000 $base --width 512; }
    ;;
22) # The number of local views per clip, 4 since round 5 (chosen under the reference loss alone): 2 and 8.
    base="--norm dyt_block --lr 4e-3 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_views2 3000 $base --views 2; }
    q1() { run 1 lr4e-3_views8 3000 $base --views 8; }
    ;;
23) # Rounds 19 and 20, objective: two transformer blocks 1.57 and 1.50, frozen DINOv3 ViT-B with a linear head 2.52
    # and 2.26, frozen ImageNet RegNetX-1.6GF 2.78 and 2.55, against 1.45 and 1.43 of the trunk trained here;
    # clip_share stays below 0.03 with every trunk. A linear head cannot align frozen features across views (dense
    # term 0.68 against 0.34). Round 23: two hidden 3 x 3 layers in the head on the two frozen transformers.
    frozen="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 frozen_dinov3_vitb16_head2 3000 $frozen --trunk dinov3_vitb16 --trunk-head 2; }
    q1() { run 1 frozen_vjepa21_vitb_head2 3000 $frozen --trunk vjepa21_vitb --trunk-head 2; }
    ;;
24) # Round 18, no pooled cross-view term in training: clip_share 0.057 and 0.059 against 0.010 and 0.007, the same
    # as with single centring added (round 17), so the pooled term is what removes the differences between clips.
    # Objective 1.60 and 1.53 against 1.45 and 1.43; without the pooled term in it, 1.43 and 1.39 against 1.42 and
    # 1.40. Rounds 21 and 22: D 128 1.27 and 1.28, D 512 1.86 and 1.85 (the objective is harder per channel as D
    # grows, D stays 256); 2 views 1.55 and 1.52. Round 20: frozen V-JEPA 2.1 ViT-B with a linear head 2.20 and
    # 2.17. Round 24: the weight of the pooled term between 0 and 1.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_nu0.1 3000 $base --nu 0.1; }
    q1() { run 1 lr4e-3_nu0.3 3000 $base --nu 0.3; }
    ;;
25) # Round 22, 8 views: 1.39 and 1.39 in 43 minutes against 1.45 and 1.43 in 28 minutes of 4 views, no gain per
    # unit of computation. Round 24, pooled weight 0.3: 1.50 and 1.46, clip_share 0.020 and 0.018. Round 23, frozen
    # DINOv3 ViT-B with two hidden layers in the head: 1.75 and 1.67, clip_share 0.003. Round 25: 12 clips per step
    # (the later --batch overrides the 6 of run) at 3000 steps, against 6 clips at 6000 steps (1.29 and 1.29); and
    # 16 steps of the recurrence per training clip instead of 10 (the evaluation keeps 10).
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_batch12 3000 $base --batch 12; }
    q1() { run 1 lr4e-3_unroll16 3000 $base --unroll 16; }
    ;;
26) # Round 23, frozen V-JEPA 2.1 ViT-B with two hidden layers in the head: 1.63 and 1.61, clip_share 0.003. Round
    # 24, pooled weight 0.1: 1.54 and 1.48, clip_share 0.033. Round 26: weight decay, 0.02 since the start.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_wd0 3000 $base --weight-decay 0; }
    q1() { run 1 lr4e-3_wd0.1 3000 $base --weight-decay 0.1; }
    ;;
27) # The weight of the slowness term in training, 0.1 since the start; its gradient is two orders below the other
    # terms (diagnostics of round 6) and the gate is a constant per channel.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_beta0 3000 $base --beta 0; }
    q1() { run 1 lr4e-3_beta1 3000 $base --beta 1; }
    ;;
28) # Round 25, objective: 12 clips per step 1.60 and 1.54 (reference loss 1.039 and 0.989, hinge 0.056 and 0.055
    # against 0.025 and 0.029 of 6 clips per step: the hinge is evaluated on batches of 6 clips, the size of the
    # training batch of the baseline); 16 steps of the recurrence 1.62 and 1.66, gate saturated on 0.90 of the
    # channels. Neither replaces the baseline. Round 28: the weight of the dense cross-view term, 1 since the start.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_mu0.3 3000 $base --mu 0.3; }
    q1() { run 1 lr4e-3_mu3 3000 $base --mu 3; }
    ;;
29) # The weight of SVReg in training, 10 since the start.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_lam3 3000 $base --lam 3; }
    q1() { run 1 lr4e-3_lam30 3000 $base --lam 30; }
    ;;
30) # The schedule: a learning rate that ends at a tenth of its peak instead of zero, and a warmup of 600 steps
    # instead of 200.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_minlr0.1 3000 $base --min-lr 0.1; }
    q1() { run 1 lr4e-3_warmup600 3000 $base --warmup 600; }
    ;;
31) # Rounds 26 and 27, objective: weight decay 0 1.47 and 1.45, 0.1 1.42 and 1.40; slowness weight 0 1.46 and 1.43,
    # 1 1.46 and 1.44, against 1.45 and 1.43. All four lie within 0.03 of the baseline, and the spread of the
    # objective over seeds has not been measured. Round 31: the baseline with two other seeds.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_seed1 3000 $base --seed 1; }
    q1() { run 1 lr4e-3_seed2 3000 $base --seed 2; }
    ;;
32) # Weight decay beyond 0.1, the one direction of round 26 that lowered the objective.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_wd0.3 3000 $base --weight-decay 0.3; }
    q1() { run 1 lr4e-3_wd1 3000 $base --weight-decay 1; }
    ;;
33) # Rounds 28 and 29, objective: dense weight 0.3 1.58 and 1.63, 3 1.61 and 1.59 (clip_share 0.024 and 0.023,
    # rank 192 and 184), the weight of 1 stays; SVReg weight 3 1.41 and 1.40, 30 1.51 and 1.48, against 1.45 and
    # 1.43. Round 33: SVReg weight below 3, down to none (the hinge on the principal axes remains).
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_lam1 3000 $base --lam 1; }
    q1() { run 1 lr4e-3_lam0 3000 $base --lam 0; }
    ;;
34) # The two changes that lowered the objective, weight decay 0.1 (round 26) and SVReg weight 3 (round 29),
    # together, at 3000 and at 6000 steps (baseline 1.45 and 1.43, 1.29 and 1.29).
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_wd0.1_lam3 3000 $base --weight-decay 0.1 --lam 3; }
    q1() { run 1 lr4e-3_wd0.1_lam3_6000 6000 $base --weight-decay 0.1 --lam 3; }
    ;;
35) # Round 31, the baseline with seeds 1 and 2: 1.41 and 1.40, 1.41 and 1.40, against 1.45 and 1.43 of seed 0, a
    # spread of 0.04 over seeds. Rounds 26 to 32 (weight decay 0 to 1, slowness weight 0 and 1, SVReg weight 3 and
    # 30, final learning rate, warmup) all lie between 1.38 and 1.51 and none but SVReg weight 30 leaves that
    # spread: the scalar settings sit on a plateau at 3000 steps. The number of steps is what moves the objective
    # (1.45 and 1.43 at 3000, 1.29 and 1.29 at 6000). Round 35: 12000 steps, on two and on three datasets.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97"
    q0() { run 0 lr4e-3_12000 12000 $base --datasets epic_kitchens_100 walking_tours; }
    q1() { run 1 lr4e-3_12000_ego 12000 $base --datasets epic_kitchens_100 walking_tours egocentric_100k; }
    ;;
36) # Round 33, objective: SVReg weight 1 1.39 and 1.40, none 1.38 and 1.40; with the hinge on the principal axes
    # SVReg changes nothing in training. Round 34, weight decay 0.1 and SVReg weight 3: 1.39 and 1.37 at 3000
    # steps, 1.24 and 1.24 at 6000 steps against 1.29 and 1.29 of round 16, a difference of the size of the spread
    # over seeds at 3000 steps. Round 36: the spread at 6000 steps (round 16 with seed 1), and no SVReg at all with
    # weight decay 0.1 at 6000 steps.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_6000_seed1 6000 $base --seed 1; }
    q1() { run 1 lr4e-3_wd0.1_lam0_6000 6000 $base --weight-decay 0.1 --lam 0; }
    ;;
37) # The two frozen reference trunks beside the trunk trained here, as the user set out: the trunk frozen, a
    # trainable 1 x 1 projection to g and the gate logit, the same recurrence, predictor and loss terms. Rounds 20
    # and 23 ran them under the recipe of round 15; round 37 runs them under the recipe of round 34 (weight decay
    # 0.1, SVReg weight 3, 6000 steps, 1.24 and 1.24 with the trunk trained here). They are run again whenever the
    # loss terms or the number of steps of the incumbent change.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 frozen_dinov3_vitb16_wd0.1_lam3_6000 6000 $base --weight-decay 0.1 --lam 3 --trunk dinov3_vitb16; }
    q1() { run 1 frozen_vjepa21_vitb_wd0.1_lam3_6000 6000 $base --weight-decay 0.1 --lam 3 --trunk vjepa21_vitb; }
    ;;
38) # Round 19 ran the two transformer blocks with the fused attention kernel in bfloat16; Sun et al. (arXiv
    # 2611.21596, appendix D.3) report low-rank phases from the backward pass of that kernel in bfloat16. Round 38:
    # the same two blocks with attention as an explicit product in single precision, and the fused kernel again
    # under the same recipe, both with weight decay 0.1 and SVReg weight 3 at 3000 steps (1.39 and 1.37 without
    # the blocks).
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 attention2_fp32 3000 $base --weight-decay 0.1 --lam 3 --attention 2 --attention-fp32; }
    q1() { run 1 attention2_fused 3000 $base --weight-decay 0.1 --lam 3 --attention 2; }
    ;;
39) # Round 35, 12000 steps: 1.20 and 1.20 on two datasets (1.29 and 1.29 at 6000 steps, 1.45 and 1.43 at 3000),
    # 1.23 and 1.26 with the Egocentric subset as a third dataset (1.03 on its own held-out clips); the subset is
    # not extended. Diagnostics of rounds 34 and 18 (diagnose.py, supply): the share of the variance between
    # samples that lies between clips is 0.024 and 0.036 at the output of the trunk, 0.021 and 0.047 in the
    # feature g, and 0.006 and 0.005 in the state z; the effective rank is 99 in g and 201 in z. The recurrence is
    # where the differences between clips go. Round 39: the bound of the gate lowered to 0.5 and to 0.01, where
    # the state is the feature of the current frame pair (0 itself has no finite gradient for dt below 16.7 ms).
    # The evaluation uses the same bound as the training, so the state it scores is a different one per run.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --datasets epic_kitchens_100 walking_tours --weight-decay 0.1 --lam 3"
    q0() { run 0 gammamax0.5 3000 $base --gamma-max 0.5; }
    q1() { run 1 gammamax0.01 3000 $base --gamma-max 0.01; }
    ;;
40) # Round 36, 6000 steps: seed 1 of the baseline 1.25 and 1.26 against 1.29 and 1.29 of seed 0, the same spread
    # of 0.04 as at 3000 steps; weight decay 0.1 without SVReg 1.26 and 1.29. Weight decay 0.1 with SVReg weight
    # 3 (1.24 and 1.24, round 34) is therefore inside the spread of the baseline. Round 37, the frozen trunks
    # with a linear projection at 6000 steps: DINOv3 2.40 and 2.12, V-JEPA 2.1 2.16 and 2.09. Round 40: 12000
    # steps, the baseline with seed 1 (the spread at the length of round 35, 1.20 and 1.20, against which the
    # round with LAVIB is read) and weight decay 0.1 with SVReg weight 3.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_12000_seed1 12000 $base --seed 1; }
    q1() { run 1 lr4e-3_wd0.1_lam3_12000 12000 $base --weight-decay 0.1 --lam 3; }
    ;;
41) # Round 38, two transformer blocks at 3000 steps: attention in single precision 1.57 and 1.54, the fused kernel
    # 1.56 and 1.50, the same within the spread and both above 1.39 and 1.37 without the blocks. Round 39, the
    # bound of the gate at 0.5 and at 0.01: 1.40 and 1.35, 1.40 and 1.34, clip_share 0.005 and 0.004 as with
    # 0.97; the recurrence is not where the differences between clips go, and it adds nothing to the objective.
    # Round 40, 12000 steps: seed 1 1.18 and 1.18 (seed 0 1.20 and 1.20), weight decay 0.1 with SVReg weight 3
    # 1.19 and 1.17. Every scalar setting lies inside the spread over seeds; the number of steps is what lowers
    # the objective (1.42, 1.27, 1.19 at 3000, 6000, 12000). Round 41: 24000 steps on one card; on the other,
    # 12000 steps with an average of the parameters (the run reports both the parameters and their average),
    # then the frozen V-JEPA 2.1 trunk with a linear projection at the 12000 steps of the incumbent.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_24000 24000 $base; }
    q1() { run 1 lr4e-3_12000_ema0.9995 12000 $base --ema 0.9995
           run 1 frozen_vjepa21_vitb_12000 12000 $base --trunk vjepa21_vitb; }
    ;;
42) # Round 41: 24000 steps 1.21 and 1.14 (12000 steps: 1.20 and 1.20, 1.18 and 1.18, 1.23 and 1.21 over three
    # runs); the reference loss still falls (0.83 and 0.84 against 0.89 to 0.91) while the hinge rises on
    # EPIC-Kitchens, and the mean of the two columns moves by 0.02, the size of the spread. The average of the
    # parameters at 12000 steps: 1.22 and 1.20 against 1.23 and 1.21 of the parameters themselves, no gain. The
    # frozen V-JEPA 2.1 trunk at 12000 steps: 1.98 and 1.98. Round 42 adds LAVIB (27423 segments of one second
    # at 60 frames per second from 12662 recordings, 23989 of them for training) as a third dataset: at 12000
    # steps, the total of the runs on two datasets, and at 18000 steps, where EPIC-Kitchens and Walking Tours
    # receive the 6000 steps each that they receive in those runs.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours lavib"
    q0() { run 0 lr4e-3_lavib_12000 12000 $base; }
    q1() { run 1 lr4e-3_lavib_18000 18000 $base; }
    ;;
43) # Round 42, LAVIB as a third dataset at 12000 steps: 1.23 and 1.25 (1.04 on its own held-out clips), above the
    # 1.18 to 1.23 and 1.18 to 1.21 of two datasets; the dense cross-view term carries the difference. The run at
    # 18000 steps stopped at step 14400 with CUDA_ERROR_LAUNCH_TIMEOUT (Xid 8 of the driver on card 1). A run of
    # 12000 steps with 6 clips reads 72000 clips, fewer than the 122597 training clips of the two datasets: no
    # clip is read twice, and further data cannot lower the loss on held-out clips of datasets that then receive
    # fewer steps. Round 43: the run at 18000 steps again, and 24000 steps on two datasets with seed 1 (seed 0:
    # 1.21 and 1.14).
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 lr4e-3_24000_seed1 24000 $base --seed 1; }
    q1() { run 1 lr4e-3_lavib_18000 18000 $base lavib; }
    ;;
44) # Round 43: 24000 steps with seed 1 1.18 and 1.15, LAVIB at 18000 steps 1.24 and 1.21. The checkpoint of 24000
    # steps reads 0.250 on the 10 nearest neighbours of Imagenette against 0.214 at initialization, and its dense
    # latent follows edges: the symmetric cross-view terms draw the global view towards what a crop of 6 x 6 cells
    # can see. Round 44: the directed form (--directed), the local view regressing the detached global view through
    # a predictor, with two seeds. The symmetric runs of 12000 steps to compare with are round35/lr4e-3_12000
    # (seed 0) and round40/lr4e-3_12000_seed1. The dense and pooled terms of a directed run are regression errors:
    # the held-out objective does not compare with the rounds before, and the runs are read with
    # compare_checkpoints.py.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    q0() { run 0 directed_12000 12000 $base --directed; }
    q1() { run 1 directed_12000_seed1 12000 $base --directed --seed 1; }
    ;;
45) # Round 44 was stopped near step 1200 of 12000 and has no result. Round 45: a latent of 8 dimensions, reached in
    # steps: stage 4 at 96 channels instead of 912, so that the trunk narrows 408 -> 96 -> 16 (g and the gate logit, 8
    # each) rather than widening to 912 before the head. The hidden layer of the velocity field and of the cross-view
    # predictors stays at 256, so that the predictors are those of D = 256. One run with the directed cross-view
    # terms, one with the symmetric ones. The slow channel is 1 of the 8. The objective does not compare across D;
    # the runs are read with compare_checkpoints.py.
    base="--norm dyt_block --lr 4e-3 --views 4 --spectral 10 --gamma-max 0.97 --datasets epic_kitchens_100 walking_tours"
    narrow="--width 8 --stage4-width 96 --predictor-width 256"
    q0() { run 0 d8_s96_directed 12000 $base $narrow --directed; }
    q1() { run 1 d8_s96_symmetric 12000 $base $narrow; }
    ;;
*)
    echo "round $round is not defined" >&2
    exit 2
    ;;
esac
both q0 q1
