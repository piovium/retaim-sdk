// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

#ifndef RETAIM_STS_FFI_H
#define RETAIM_STS_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STS_GLOBAL_DIM 32
#define STS_CORE_TOKENS 16
#define STS_CTX_TOKENS 24
#define STS_NUM_TOKENS (STS_CORE_TOKENS + STS_CTX_TOKENS)
#define STS_TOKEN_FEAT_DIM 16
#define STS_OBS_F32_DIM (STS_GLOBAL_DIM + STS_NUM_TOKENS * STS_TOKEN_FEAT_DIM)
#define STS_VOCAB_SIZE 768
#define STS_PRIV_DIM 16
#define STS_ACTION_DIM 76
#define STS_NUM_ENCOUNTERS 7

typedef struct StsBattle StsBattle;

StsBattle* sts_bc_create(uint64_t seed, int encounter_idx, int ascension);
StsBattle* sts_bc_clone(const StsBattle* src);
void sts_bc_destroy(StsBattle* bc);

int sts_bc_is_terminal(const StsBattle* bc);
int sts_bc_outcome(const StsBattle* bc); // 0 = ongoing, 1 = victory, 2 = loss
float sts_bc_player_hp_frac(const StsBattle* bc);
float sts_bc_enemy_hp_frac(const StsBattle* bc);
int sts_bc_player_max_hp(const StsBattle* bc);
int sts_bc_player_block(const StsBattle* bc);
int sts_bc_player_energy(const StsBattle* bc);
int sts_bc_incoming_damage(const StsBattle* bc);

int sts_bc_legal_mask(const StsBattle* bc, float* out_mask);
int sts_bc_step(StsBattle* bc, int action, uint64_t step_seed, float* out_hp_delta);

int sts_bc_encode_public(
    const StsBattle* bc,
    float* out_obs_f32,
    int32_t* out_token_ids,
    float* out_action_mask
);
void sts_bc_encode_privileged(const StsBattle* bc, float* out_priv_f32);
uint64_t sts_bc_public_hash(const StsBattle* bc);
void sts_bc_determinize_hidden(StsBattle* bc, uint64_t seed);

#ifdef __cplusplus
}
#endif

#endif // RETAIM_STS_FFI_H
