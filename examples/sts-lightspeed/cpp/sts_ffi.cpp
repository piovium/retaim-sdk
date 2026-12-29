// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

#include "sts_ffi.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <utility>
#include <vector>

#include "combat/BattleContext.h"
#include "game/GameContext.h"
#include "sim/search/Action.h"

struct StsBattle {
    sts::BattleContext bc;
};

namespace {

inline uint64_t splitmix64(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline void fnv_mix(uint64_t& h, uint64_t v) {
    h ^= v;
    h *= 0x0100000001b3ULL;
}

inline int32_t card_vocab(sts::CardId id) {
    const int raw = static_cast<int>(id);
    if (raw <= 0) return 0;
    const int v = 2 + raw;
    return (v < 400) ? v : 399;
}

inline int32_t monster_vocab(sts::MonsterId id) {
    const int raw = static_cast<int>(id);
    if (raw <= 0) return 0;
    const int v = 400 + raw;
    return (v < 490) ? v : 489;
}

inline int32_t relic_vocab(sts::RelicId id) {
    const int raw = static_cast<int>(id);
    if (raw < 0) return 0;
    const int v = 490 + raw;
    return (v < 760) ? v : 759;
}

sts::MonsterEncounter pick_encounter(int idx) {
    static constexpr sts::MonsterEncounter kEncounters[STS_NUM_ENCOUNTERS] = {
        sts::MonsterEncounter::CULTIST,
        sts::MonsterEncounter::JAW_WORM,
        sts::MonsterEncounter::TWO_LOUSE,
        sts::MonsterEncounter::SMALL_SLIMES,
        sts::MonsterEncounter::BLUE_SLAVER,
        sts::MonsterEncounter::LOOTER,
        sts::MonsterEncounter::RED_SLAVER,
    };
    const int clamped = ((idx % STS_NUM_ENCOUNTERS) + STS_NUM_ENCOUNTERS) % STS_NUM_ENCOUNTERS;
    return kEncounters[clamped];
}

int encode_encounter_idx(sts::MonsterEncounter enc) {
    switch (enc) {
        case sts::MonsterEncounter::CULTIST: return 0;
        case sts::MonsterEncounter::JAW_WORM: return 1;
        case sts::MonsterEncounter::TWO_LOUSE: return 2;
        case sts::MonsterEncounter::SMALL_SLIMES: return 3;
        case sts::MonsterEncounter::BLUE_SLAVER: return 4;
        case sts::MonsterEncounter::LOOTER: return 5;
        case sts::MonsterEncounter::RED_SLAVER: return 6;
        default: return 0;
    }
}

struct PileEntry {
    uint16_t card_id;
    uint8_t upgraded;
    uint8_t cost_type_flags;
    int count;
};

template <typename Container>
std::vector<PileEntry> canonical_pile_multiset(const Container& pile) {
    std::vector<std::pair<uint32_t, PileEntry>> items;
    items.reserve(static_cast<size_t>(pile.size()));
    for (int i = 0; i < static_cast<int>(pile.size()); ++i) {
        const auto& c = pile[i];
        const uint16_t cid = static_cast<uint16_t>(c.getId());
        const uint8_t upg = c.isUpgraded() ? 1 : 0;
        const uint8_t flags = static_cast<uint8_t>(static_cast<int>(c.getType()) & 0x7);
        const uint32_t key = (static_cast<uint32_t>(cid) << 1) | static_cast<uint32_t>(upg);
        items.push_back({key, PileEntry{cid, upg, flags, 1}});
    }
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    std::vector<PileEntry> out;
    out.reserve(items.size());
    for (const auto& kv : items) {
        if (!out.empty() && out.back().card_id == kv.second.card_id &&
            out.back().upgraded == kv.second.upgraded) {
            out.back().count += 1;
        } else {
            out.push_back(kv.second);
        }
    }
    return out;
}

inline int monster_incoming_damage(const sts::BattleContext& bc, const sts::Monster& m) {
    if (!m.isAlive() || !m.isAttacking()) return 0;
    const auto di = m.getMoveBaseDamage(bc);
    if (di.damage <= 0 || di.attackCount <= 0) return 0;
    const int per_hit = std::max(0, m.calculateDamageToPlayer(bc, di.damage));
    return per_hit * di.attackCount;
}

inline sts::search::Action decode_action(const sts::BattleContext& bc, int action) {
    if (action >= 0 && action < 50) {
        const int hand_idx = action / 5;
        const int target_idx = action % 5;
        return sts::search::Action(sts::search::ActionType::CARD, hand_idx, target_idx);
    }
    if (action >= 50 && action < 60) {
        if (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::EXHAUST_MANY ||
            bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::GAMBLE) {
            return sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT, 0);
        }
        return sts::search::Action(sts::search::ActionType::SINGLE_CARD_SELECT, action - 50);
    }
    if (action >= 60 && action < 75) {
        const int pot_idx = (action - 60) / 5;
        const int target_idx = (action - 60) % 5;
        return sts::search::Action(sts::search::ActionType::POTION, pot_idx, target_idx);
    }
    return sts::search::Action(sts::search::ActionType::END_TURN);
}

inline void write_pile_tokens(
    const std::vector<PileEntry>& entries,
    int max_slots,
    int token_offset,
    float* tok_base,
    int32_t* tok_ids
) {
    const int n = std::min(static_cast<int>(entries.size()), max_slots);
    for (int i = 0; i < n; ++i) {
        const auto& e = entries[i];
        const int slot = token_offset + i;
        tok_ids[slot] = card_vocab(static_cast<sts::CardId>(e.card_id));
        float* f = tok_base + slot * STS_TOKEN_FEAT_DIM;
        f[0] = 1.0f;
        f[1] = static_cast<float>(e.count) / 10.0f;
        f[2] = e.upgraded ? 1.0f : 0.0f;
        const int t = static_cast<int>(e.cost_type_flags);
        if (t >= 0 && t < 5) {
            f[3 + t] = 1.0f;
        }
    }
}

} // namespace

extern "C" {

StsBattle* sts_bc_create(uint64_t seed, int encounter_idx, int ascension) {
    auto* wrap = new StsBattle();
    sts::g_debug_bc = &wrap->bc;
    sts::GameContext gc(sts::CharacterClass::IRONCLAD, seed, ascension);
    // Use a deterministic Ironclad starting HP and deck from GameContext.
    wrap->bc.init(gc, pick_encounter(encounter_idx));
    return wrap;
}

StsBattle* sts_bc_clone(const StsBattle* src) {
    if (!src) return nullptr;
    return new StsBattle(*src);
}

void sts_bc_destroy(StsBattle* bc) {
    delete bc;
}

int sts_bc_is_terminal(const StsBattle* bc) {
    if (!bc) return 1;
    return (bc->bc.outcome != sts::Outcome::UNDECIDED) ? 1 : 0;
}

int sts_bc_outcome(const StsBattle* bc) {
    if (!bc) return 2;
    switch (bc->bc.outcome) {
        case sts::Outcome::PLAYER_VICTORY: return 1;
        case sts::Outcome::PLAYER_LOSS: return 2;
        default: return 0;
    }
}

float sts_bc_player_hp_frac(const StsBattle* bc) {
    if (!bc || bc->bc.player.maxHp <= 0) return 0.0f;
    return static_cast<float>(std::max(0, bc->bc.player.curHp)) /
           static_cast<float>(bc->bc.player.maxHp);
}

float sts_bc_enemy_hp_frac(const StsBattle* bc) {
    if (!bc) return 0.0f;
    int cur = 0;
    int maxh = 0;
    const int n = std::min(bc->bc.monsters.monsterCount, 5);
    for (int i = 0; i < n; ++i) {
        const auto& m = bc->bc.monsters.arr[i];
        maxh += std::max(0, m.maxHp);
        if (m.isAlive()) {
            cur += std::max(0, m.curHp);
        }
    }
    return (maxh > 0) ? (static_cast<float>(cur) / static_cast<float>(maxh)) : 0.0f;
}

int sts_bc_player_max_hp(const StsBattle* bc) {
    return (bc && bc->bc.player.maxHp > 0) ? bc->bc.player.maxHp : 80;
}

int sts_bc_player_block(const StsBattle* bc) {
    return bc ? bc->bc.player.block : 0;
}

int sts_bc_player_energy(const StsBattle* bc) {
    return bc ? bc->bc.player.energy : 0;
}

int sts_bc_incoming_damage(const StsBattle* bc) {
    if (!bc) return 0;
    int total = 0;
    const int n = std::min(bc->bc.monsters.monsterCount, 5);
    for (int i = 0; i < n; ++i) {
        total += monster_incoming_damage(bc->bc, bc->bc.monsters.arr[i]);
    }
    return total;
}

int sts_bc_legal_mask(const StsBattle* bc_wrap, float* out_mask) {
    if (!out_mask) return 0;
    std::memset(out_mask, 0, sizeof(float) * STS_ACTION_DIM);
    if (!bc_wrap || bc_wrap->bc.outcome != sts::Outcome::UNDECIDED) {
        return 0;
    }
    const auto& bc = bc_wrap->bc;
    int count = 0;

    if (bc.inputState == sts::InputState::PLAYER_NORMAL) {
        const int n_hand = std::min(bc.cards.cardsInHand, 10);
        for (int h = 0; h < n_hand; ++h) {
            const auto& c = bc.cards.hand[h];
            if (c.requiresTarget()) {
                for (int t = 0; t < 5; ++t) {
                    const sts::search::Action a(sts::search::ActionType::CARD, h, t);
                    if (a.isValidAction(bc)) {
                        out_mask[h * 5 + t] = 1.0f;
                        ++count;
                    }
                }
            } else {
                const sts::search::Action a(sts::search::ActionType::CARD, h, 0);
                if (a.isValidAction(bc)) {
                    out_mask[h * 5] = 1.0f;
                    ++count;
                }
            }
        }

        const int n_pot = std::min(bc.potionCapacity, 3);
        for (int p = 0; p < n_pot; ++p) {
            const auto pot = bc.potions[p];
            if (pot == sts::Potion::INVALID || pot == sts::Potion::EMPTY_POTION_SLOT) continue;
            if (sts::potionRequiresTarget(pot)) {
                for (int t = 0; t < 5; ++t) {
                    const sts::search::Action a(sts::search::ActionType::POTION, p, t);
                    if (a.isValidAction(bc)) {
                        out_mask[60 + p * 5 + t] = 1.0f;
                        ++count;
                    }
                }
            } else {
                const sts::search::Action a(sts::search::ActionType::POTION, p, 0);
                if (a.isValidAction(bc)) {
                    out_mask[60 + p * 5] = 1.0f;
                    ++count;
                }
            }
        }

        out_mask[75] = 1.0f;
        ++count;
        return count;
    }

    if (bc.inputState == sts::InputState::CARD_SELECT) {
        if (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::EXHAUST_MANY ||
            bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::GAMBLE) {
            out_mask[50] = 1.0f;
            return 1;
        }
        for (int i = 0; i < 10; ++i) {
            const sts::search::Action a(sts::search::ActionType::SINGLE_CARD_SELECT, i);
            if (a.isValidAction(bc)) {
                out_mask[50 + i] = 1.0f;
                ++count;
            }
        }
        if (count == 0) {
            out_mask[50] = 1.0f;
            count = 1;
        }
        return count;
    }

    out_mask[75] = 1.0f;
    return 1;
}

int sts_bc_step(StsBattle* bc_wrap, int action, uint64_t step_seed, float* out_hp_delta) {
    if (!bc_wrap) {
        if (out_hp_delta) *out_hp_delta = 0.0f;
        return 2;
    }
    auto& bc = bc_wrap->bc;
    sts::g_debug_bc = &bc;
    if (bc.outcome != sts::Outcome::UNDECIDED) {
        if (out_hp_delta) *out_hp_delta = 0.0f;
        return sts_bc_outcome(bc_wrap);
    }
    const int hp_before = bc.player.curHp;

    if (step_seed != 0) {
        uint64_t s = step_seed;
        bc.aiRng = sts::Random(splitmix64(s));
        bc.cardRandomRng = sts::Random(splitmix64(s));
        bc.miscRng = sts::Random(splitmix64(s));
        bc.monsterHpRng = sts::Random(splitmix64(s));
        bc.potionRng = sts::Random(splitmix64(s));
        bc.shuffleRng = sts::Random(splitmix64(s));
    }

    if (bc.inputState == sts::InputState::CARD_SELECT) {
        sts::search::Action a = decode_action(bc, action);
        if (!a.isValidAction(bc)) {
            const auto valid = sts::search::Action::enumerateCardSelectActions(bc);
            if (!valid.empty()) {
                a = valid[0];
            } else {
                // Recover safely without executing an invalid END_TURN (which aborts under sts_asserts).
                bc.setState(sts::InputState::EXECUTING_ACTIONS);
                bc.executeActions();
                if (out_hp_delta) {
                    *out_hp_delta = static_cast<float>(bc.player.curHp - hp_before);
                }
                return sts_bc_outcome(bc_wrap);
            }
        }
        a.execute(bc);
    } else if (bc.inputState == sts::InputState::PLAYER_NORMAL) {
        sts::search::Action a = decode_action(bc, action);
        if (!a.isValidAction(bc)) {
            a = sts::search::Action(sts::search::ActionType::END_TURN);
        }
        a.execute(bc);
    } else {
        bc.setState(sts::InputState::EXECUTING_ACTIONS);
        bc.executeActions();
    }

    if (out_hp_delta) {
        *out_hp_delta = static_cast<float>(bc.player.curHp - hp_before);
    }
    return sts_bc_outcome(bc_wrap);
}

int sts_bc_encode_public(
    const StsBattle* bc_wrap,
    float* out_obs_f32,
    int32_t* out_token_ids,
    float* out_action_mask
) {
    if (!out_obs_f32 || !out_token_ids || !out_action_mask) return 0;
    std::memset(out_obs_f32, 0, sizeof(float) * STS_OBS_F32_DIM);
    std::memset(out_token_ids, 0, sizeof(int32_t) * STS_NUM_TOKENS);
    const int legal = sts_bc_legal_mask(bc_wrap, out_action_mask);
    if (!bc_wrap) return legal;

    const auto& bc = bc_wrap->bc;
    const auto& p = bc.player;

    // 1. Global features [0..32]
    out_obs_f32[0] = static_cast<float>(std::max(0, p.curHp)) / static_cast<float>(std::max(1, p.maxHp));
    out_obs_f32[1] = static_cast<float>(p.maxHp) / 100.0f;
    out_obs_f32[2] = static_cast<float>(p.block) / 50.0f;
    out_obs_f32[3] = static_cast<float>(p.energy) / 6.0f;
    out_obs_f32[4] = static_cast<float>(p.energyPerTurn) / 6.0f;
    out_obs_f32[5] = static_cast<float>(bc.turn) / 20.0f;
    out_obs_f32[6] = static_cast<float>(bc.floorNum) / 50.0f;
    out_obs_f32[7] = static_cast<float>(bc.ascension) / 20.0f;
    out_obs_f32[8] = static_cast<float>(bc.cards.cardsInHand) / 10.0f;
    out_obs_f32[9] = static_cast<float>(bc.cards.drawPile.size()) / 30.0f;
    out_obs_f32[10] = static_cast<float>(bc.cards.discardPile.size()) / 30.0f;
    out_obs_f32[11] = static_cast<float>(bc.cards.exhaustPile.size()) / 20.0f;
    out_obs_f32[12] = static_cast<float>(p.strength) / 20.0f;
    out_obs_f32[13] = static_cast<float>(p.dexterity) / 20.0f;
    out_obs_f32[14] = static_cast<float>(p.artifact) / 5.0f;
    out_obs_f32[15] = static_cast<float>(p.getStatus<PlayerStatus::VULNERABLE>()) / 10.0f;
    out_obs_f32[16] = static_cast<float>(p.getStatus<PlayerStatus::WEAK>()) / 10.0f;
    out_obs_f32[17] = static_cast<float>(p.getStatus<PlayerStatus::FRAIL>()) / 10.0f;
    out_obs_f32[18] = static_cast<float>(p.getStatus<PlayerStatus::METALLICIZE>()) / 10.0f;
    out_obs_f32[19] = p.hasStatus<PlayerStatus::BARRICADE>() ? 1.0f : 0.0f;
    out_obs_f32[20] = (bc.inputState == sts::InputState::CARD_SELECT) ? 1.0f : 0.0f;
    out_obs_f32[21] = static_cast<float>(sts_bc_incoming_damage(bc_wrap)) / 40.0f;
    const int enc_idx = encode_encounter_idx(bc.encounter);
    out_obs_f32[22 + enc_idx] = 1.0f;
    for (int i = 0; i < 3; ++i) {
        const auto pot = bc.potions[i];
        out_obs_f32[29 + i] =
            (pot != sts::Potion::INVALID && pot != sts::Potion::EMPTY_POTION_SLOT) ? 1.0f : 0.0f;
    }

    float* tok_base = out_obs_f32 + STS_GLOBAL_DIM;

    // 2. Core tokens [0..16]: 0=player, 1..6=monsters, 6..16=hand cards
    out_token_ids[0] = 1;
    {
        float* f = tok_base;
        f[0] = 1.0f;
        f[1] = out_obs_f32[0];
        f[2] = out_obs_f32[2];
        f[3] = out_obs_f32[3];
        f[4] = out_obs_f32[12];
        f[5] = out_obs_f32[13];
        f[6] = out_obs_f32[15];
        f[7] = out_obs_f32[16];
        f[8] = out_obs_f32[17];
    }

    const int n_mon = std::min(bc.monsters.monsterCount, 5);
    for (int i = 0; i < n_mon; ++i) {
        const auto& m = bc.monsters.arr[i];
        const int slot = 1 + i;
        out_token_ids[slot] = m.isAlive() ? monster_vocab(m.id) : 0;
        float* f = tok_base + slot * STS_TOKEN_FEAT_DIM;
        f[0] = m.isAlive() ? 1.0f : 0.0f;
        f[1] = (m.maxHp > 0 && m.isAlive()) ? (static_cast<float>(m.curHp) / static_cast<float>(m.maxHp)) : 0.0f;
        f[2] = m.isAlive() ? (static_cast<float>(m.maxHp) / 150.0f) : 0.0f;
        f[3] = m.isAlive() ? (static_cast<float>(m.block) / 50.0f) : 0.0f;
        f[4] = (m.isAlive() && m.isAttacking()) ? 1.0f : 0.0f;
        if (m.isAlive() && m.isAttacking()) {
            const auto di = m.getMoveBaseDamage(bc);
            const int per_hit = std::max(0, m.calculateDamageToPlayer(bc, di.damage));
            f[5] = static_cast<float>(per_hit) / 30.0f;
            f[6] = static_cast<float>(di.attackCount) / 6.0f;
        }
        f[7] = m.isAlive() ? (static_cast<float>(m.strength) / 15.0f) : 0.0f;
        f[8] = m.isAlive() ? (static_cast<float>(m.vulnerable) / 10.0f) : 0.0f;
        f[9] = m.isAlive() ? (static_cast<float>(m.weak) / 10.0f) : 0.0f;
        f[10] = m.isAlive() ? (static_cast<float>(m.artifact) / 5.0f) : 0.0f;
        f[11] = m.isAlive() ? (static_cast<float>(static_cast<int>(m.moveHistory[0])) / 256.0f) : 0.0f;
    }

    const int n_hand = std::min(bc.cards.cardsInHand, 10);
    for (int h = 0; h < n_hand; ++h) {
        const auto& c = bc.cards.hand[h];
        const int slot = 6 + h;
        out_token_ids[slot] = card_vocab(c.getId());
        float* f = tok_base + slot * STS_TOKEN_FEAT_DIM;
        f[0] = 1.0f;
        f[1] = static_cast<float>(std::max(-1, static_cast<int>(c.costForTurn))) / 4.0f;
        f[2] = c.isUpgraded() ? 1.0f : 0.0f;
        const int ct = static_cast<int>(c.getType());
        if (ct >= 0 && ct < 5) {
            f[3 + ct] = 1.0f;
        }
        f[8] = c.requiresTarget() ? 1.0f : 0.0f;
        f[9] = c.doesExhaust() ? 1.0f : 0.0f;
        f[10] = c.isEthereal() ? 1.0f : 0.0f;
        f[11] = c.canUseOnAnyTarget(bc) ? 1.0f : 0.0f;
    }

    // 3. Context tokens [16..40]: STRICTLY ORDER-INVARIANT sorted pile multisets + relics.
    const auto draw_ms = canonical_pile_multiset(bc.cards.drawPile);
    const auto disc_ms = canonical_pile_multiset(bc.cards.discardPile);
    const auto exh_ms = canonical_pile_multiset(bc.cards.exhaustPile);
    write_pile_tokens(draw_ms, 12, STS_CORE_TOKENS + 0, tok_base, out_token_ids);
    write_pile_tokens(disc_ms, 6, STS_CORE_TOKENS + 12, tok_base, out_token_ids);
    write_pile_tokens(exh_ms, 3, STS_CORE_TOKENS + 18, tok_base, out_token_ids);

    // Emit up to 3 active relics from the public bitmask.
    int r_slot = 0;
    for (int r = 0; r < 128 && r_slot < 3; ++r) {
        const auto rid = static_cast<sts::RelicId>(r);
        if (p.hasRelicRuntime(rid)) {
            const int slot = STS_CORE_TOKENS + 21 + r_slot;
            out_token_ids[slot] = relic_vocab(rid);
            tok_base[slot * STS_TOKEN_FEAT_DIM] = 1.0f;
            ++r_slot;
        }
    }

    return legal;
}

void sts_bc_encode_privileged(const StsBattle* bc_wrap, float* out_priv_f32) {
    if (!out_priv_f32) return;
    std::memset(out_priv_f32, 0, sizeof(float) * STS_PRIV_DIM);
    if (!bc_wrap) return;
    const auto& dp = bc_wrap->bc.cards.drawPile;
    const int n = static_cast<int>(dp.size());
    // Top-8 cards about to be drawn (popped from back of drawPile in sts_lightspeed).
    for (int i = 0; i < 8 && i < n; ++i) {
        const auto& c = dp[n - 1 - i];
        out_priv_f32[i * 2] = static_cast<float>(static_cast<int>(c.getId())) / 400.0f;
        out_priv_f32[i * 2 + 1] = c.isUpgraded() ? 1.0f : 0.0f;
    }
}

uint64_t sts_bc_public_hash(const StsBattle* bc_wrap) {
    if (!bc_wrap) return 0;
    const auto& bc = bc_wrap->bc;
    const auto& p = bc.player;
    uint64_t h = 0xcbf29ce484222325ULL;
    fnv_mix(h, static_cast<uint64_t>(bc.outcome));
    fnv_mix(h, static_cast<uint64_t>(bc.inputState));
    if (bc.inputState == sts::InputState::CARD_SELECT) {
        fnv_mix(h, static_cast<uint64_t>(bc.cardSelectInfo.cardSelectTask));
        fnv_mix(h, static_cast<uint64_t>(bc.cardSelectInfo.pickCount));
        fnv_mix(h, static_cast<uint64_t>(bc.cardSelectInfo.cards.size()));
        for (int i = 0; i < static_cast<int>(bc.cardSelectInfo.cards.size()); ++i) {
            fnv_mix(h, static_cast<uint64_t>(bc.cardSelectInfo.cards[i]));
        }
    }
    fnv_mix(h, static_cast<uint64_t>(bc.turn));
    fnv_mix(h, static_cast<uint64_t>(bc.encounter));
    fnv_mix(h, static_cast<uint64_t>(p.curHp));
    fnv_mix(h, static_cast<uint64_t>(p.maxHp));
    fnv_mix(h, static_cast<uint64_t>(p.block));
    fnv_mix(h, static_cast<uint64_t>(p.energy));
    fnv_mix(h, static_cast<uint64_t>(p.strength));
    fnv_mix(h, static_cast<uint64_t>(p.dexterity));
    fnv_mix(h, static_cast<uint64_t>(p.artifact));
    fnv_mix(h, static_cast<uint64_t>(p.getStatus<PlayerStatus::VULNERABLE>()));
    fnv_mix(h, static_cast<uint64_t>(p.getStatus<PlayerStatus::WEAK>()));
    fnv_mix(h, static_cast<uint64_t>(p.getStatus<PlayerStatus::FRAIL>()));
    fnv_mix(h, static_cast<uint64_t>(p.getStatus<PlayerStatus::METALLICIZE>()));
    fnv_mix(h, static_cast<uint64_t>(p.hasStatus<PlayerStatus::BARRICADE>() ? 1 : 0));
    fnv_mix(h, p.statusBits0);
    fnv_mix(h, static_cast<uint64_t>(p.statusBits1));
    fnv_mix(h, p.relicBits0);
    fnv_mix(h, p.relicBits1);

    const int n_mon = std::min(bc.monsters.monsterCount, 5);
    for (int i = 0; i < n_mon; ++i) {
        const auto& m = bc.monsters.arr[i];
        fnv_mix(h, static_cast<uint64_t>(m.id));
        fnv_mix(h, static_cast<uint64_t>(m.isAlive() ? 1 : 0));
        fnv_mix(h, static_cast<uint64_t>(m.curHp));
        fnv_mix(h, static_cast<uint64_t>(m.block));
        fnv_mix(h, static_cast<uint64_t>(m.isAlive() ? static_cast<int>(m.moveHistory[0]) : 0));
        fnv_mix(h, m.statusBits);
        fnv_mix(h, static_cast<uint64_t>(m.strength));
        fnv_mix(h, static_cast<uint64_t>(m.vulnerable));
        fnv_mix(h, static_cast<uint64_t>(m.weak));
        fnv_mix(h, static_cast<uint64_t>(m.artifact));
    }

    const int n_hand = std::min(bc.cards.cardsInHand, 10);
    fnv_mix(h, static_cast<uint64_t>(n_hand));
    for (int i = 0; i < n_hand; ++i) {
        const auto& c = bc.cards.hand[i];
        fnv_mix(h, static_cast<uint64_t>(c.getId()));
        fnv_mix(h, static_cast<uint64_t>(c.isUpgraded()));
        fnv_mix(h, static_cast<uint64_t>(c.costForTurn));
    }

    for (const auto& e : canonical_pile_multiset(bc.cards.drawPile)) {
        fnv_mix(h, 0xD100ULL ^ (static_cast<uint64_t>(e.card_id) << 8) ^ e.upgraded);
        fnv_mix(h, static_cast<uint64_t>(e.count));
    }
    for (const auto& e : canonical_pile_multiset(bc.cards.discardPile)) {
        fnv_mix(h, 0xD200ULL ^ (static_cast<uint64_t>(e.card_id) << 8) ^ e.upgraded);
        fnv_mix(h, static_cast<uint64_t>(e.count));
    }
    for (const auto& e : canonical_pile_multiset(bc.cards.exhaustPile)) {
        fnv_mix(h, 0xD300ULL ^ (static_cast<uint64_t>(e.card_id) << 8) ^ e.upgraded);
        fnv_mix(h, static_cast<uint64_t>(e.count));
    }
    for (int i = 0; i < 3; ++i) {
        fnv_mix(h, static_cast<uint64_t>(bc.potions[i]));
    }
    return h;
}

void sts_bc_determinize_hidden(StsBattle* bc_wrap, uint64_t seed) {
    if (!bc_wrap) return;
    auto& bc = bc_wrap->bc;
    uint64_t s = seed ^ 0x517cc1b727220a95ULL;

    // Do not permute drawPile during draw-pile-indexed CARD_SELECT prompts
    // (SECRET_TECHNIQUE/SECRET_WEAPON/SEEK), which expose concrete pile indices.
    const bool lock_draw_pile =
        (bc.inputState == sts::InputState::CARD_SELECT) &&
        (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::SECRET_TECHNIQUE ||
         bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::SECRET_WEAPON ||
         bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::SEEK);
    if (!lock_draw_pile) {
        // Canonicalize drawPile order first so Fisher-Yates depends strictly on the public
        // multiset and `seed` — never on the original hidden permutation order!
        auto& dp = bc.cards.drawPile;
        std::sort(dp.begin(), dp.end(), [](const sts::CardInstance& a, const sts::CardInstance& b) {
            if (a.getId() != b.getId()) return static_cast<int>(a.getId()) < static_cast<int>(b.getId());
            if (a.isUpgraded() != b.isUpgraded()) return a.isUpgraded() < b.isUpgraded();
            if (a.cost != b.cost) return a.cost < b.cost;
            if (a.costForTurn != b.costForTurn) return a.costForTurn < b.costForTurn;
            if (a.specialData != b.specialData) return a.specialData < b.specialData;
            if (a.freeToPlayOnce != b.freeToPlayOnce) return a.freeToPlayOnce < b.freeToPlayOnce;
            return a.retain < b.retain;
        });
        const int n = static_cast<int>(dp.size());
        for (int i = n - 1; i > 0; --i) {
            const int j = static_cast<int>(splitmix64(s) % static_cast<uint64_t>(i + 1));
            std::swap(dp[i], dp[j]);
        }
    }

    // Re-seed hidden future RNG streams without modifying visible current-turn intents.
    bc.aiRng = sts::Random(splitmix64(s));
    bc.cardRandomRng = sts::Random(splitmix64(s));
    bc.miscRng = sts::Random(splitmix64(s));
    bc.monsterHpRng = sts::Random(splitmix64(s));
    bc.potionRng = sts::Random(splitmix64(s));
    bc.shuffleRng = sts::Random(splitmix64(s));
}

} // extern "C"
