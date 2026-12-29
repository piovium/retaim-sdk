// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

//! Loader for MIT `pkmn/randbats` (`gen9randombattle.json`) and MIT `smogon/pokemon-showdown`
//! (`pokedex.json`, `moves.json`), dense vocab builder, and species-clause team generator.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::str::FromStr;

use poke_engine::choices::{Choices, MOVES, MoveCategory};
use poke_engine::engine::abilities::Abilities;
use poke_engine::engine::items::Items;
use poke_engine::pokemon::PokemonName;
use poke_engine::state::{Move, Pokemon, PokemonMoves, PokemonNature, PokemonStatus, PokemonType};
use retaim_sdk_core::SplitMix64;
use serde::Deserialize;

pub const VOCAB_SIZE: usize = 2048;
/// Items present in `gen9randombattle.json` but absent from `poke-engine 0.0.48`'s `Items` enum.
pub const MISSING_POKE_ENGINE_ITEMS: &[&str] = &["leppaberry", "lightclay", "scopelens"];
/// Expected playable Gen 9 Random Battle species count: `509` randbats minus `Ditto`
/// (`moves: ["Transform"]`, `len < 4`; `Imposter`/`Transform` are unimplemented in `poke-engine 0.0.48`).
pub const EXPECTED_RANDBATS_SPECIES: usize = 508;

/// Map `poke-engine` runtime `FormeChange` IDs back to their base `gen9randombattle.json` species.
#[inline]
pub fn base_randbat_species(id: PokemonName) -> PokemonName {
    match id {
        PokemonName::PALAFINHERO => PokemonName::PALAFIN,
        PokemonName::MIMIKYUBUSTED => PokemonName::MIMIKYU,
        PokemonName::EISCUENOICE => PokemonName::EISCUE,
        PokemonName::MORPEKOHANGRY => PokemonName::MORPEKO,
        PokemonName::MINIORMETEOR => PokemonName::MINIOR,
        PokemonName::WISHIWASHISCHOOL => PokemonName::WISHIWASHI,
        other => other,
    }
}

/// True iff `poke-engine 0.0.48`'s `base_stats()` table defines distinct stats for this forme.
#[inline]
pub fn forme_has_distinct_base_stats(id: PokemonName) -> bool {
    matches!(
        id,
        PokemonName::PALAFINHERO
            | PokemonName::EISCUENOICE
            | PokemonName::MINIORMETEOR
            | PokemonName::WISHIWASHISCHOOL
    )
}

const TRANSFORMED_FORMES: &[PokemonName] = &[
    PokemonName::PALAFINHERO,
    PokemonName::MIMIKYUBUSTED,
    PokemonName::EISCUENOICE,
    PokemonName::MORPEKOHANGRY,
    PokemonName::MINIORMETEOR,
    PokemonName::WISHIWASHISCHOOL,
];

#[derive(Debug, Deserialize)]
struct RawRandbatSpecies {
    level: i8,
    #[serde(default)]
    abilities: Vec<String>,
    #[serde(default)]
    items: Vec<String>,
    #[serde(default)]
    evs: HashMap<String, u8>,
    #[serde(default)]
    ivs: HashMap<String, u8>,
    #[serde(default)]
    roles: BTreeMap<String, RawRandbatRole>,
}

#[derive(Debug, Deserialize)]
struct RawRandbatRole {
    #[serde(default)]
    abilities: Vec<String>,
    #[serde(default)]
    items: Vec<String>,
    #[serde(rename = "teraTypes", default)]
    tera_types: Vec<String>,
    #[serde(default)]
    moves: Vec<String>,
    #[serde(default)]
    evs: HashMap<String, u8>,
    #[serde(default)]
    ivs: HashMap<String, u8>,
}

#[derive(Debug, Deserialize)]
struct RawDexEntry {
    #[serde(default)]
    num: i32,
    #[serde(default)]
    types: Vec<String>,
    #[serde(rename = "baseStats", default)]
    base_stats: Option<RawBaseStats>,
    #[serde(default)]
    weightkg: f32,
}

#[derive(Debug, Deserialize)]
struct RawBaseStats {
    hp: i16,
    atk: i16,
    def: i16,
    spa: i16,
    spd: i16,
    spe: i16,
}

#[derive(Debug, Deserialize)]
struct RawMoveMeta {
    #[serde(default)]
    pp: i8,
}

#[derive(Clone, Debug)]
pub struct RoleSpec {
    pub abilities: Vec<Abilities>,
    pub items: Vec<Items>,
    pub tera_types: Vec<PokemonType>,
    pub moves: Vec<Choices>,
    pub evs: (u8, u8, u8, u8, u8, u8),
    pub ivs: (u8, u8, u8, u8, u8, u8),
}

#[derive(Clone, Debug)]
pub struct SpeciesSpec {
    pub name: PokemonName,
    pub dex_num: i32,
    pub level: i8,
    pub types: (PokemonType, PokemonType),
    pub base_stats: (i16, i16, i16, i16, i16, i16),
    pub weight_kg: f32,
    pub roles: Vec<RoleSpec>,
}

pub struct RandbatsData {
    pub species: Vec<SpeciesSpec>,
    pub by_name: HashMap<i16, usize>,
    pub move_max_pp: HashMap<i16, i8>,
    pub species_vocab: HashMap<i16, i32>,
    pub move_vocab: HashMap<i16, i32>,
    pub ability_vocab: HashMap<i16, i32>,
    pub item_vocab: HashMap<i16, i32>,
    pub type_vocab: HashMap<u8, i32>,
    pub vocab_used: usize,
    pub remapped_missing_items: usize,
}

fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn parse_type(s: &str) -> PokemonType {
    PokemonType::from_str(&norm(s)).unwrap_or(PokemonType::TYPELESS)
}

fn parse_item_checked(raw: &str, remapped: &mut usize) -> Items {
    let k = norm(raw);
    if MISSING_POKE_ENGINE_ITEMS.contains(&k.as_str()) {
        *remapped += 1;
        return Items::NONE;
    }
    Items::from_str(&k).unwrap_or(Items::NONE)
}

fn parse_evs(
    map: &HashMap<String, u8>,
    fallback: &HashMap<String, u8>,
) -> (u8, u8, u8, u8, u8, u8) {
    let get = |k: &str| {
        map.get(k)
            .or_else(|| fallback.get(k))
            .copied()
            .unwrap_or(84)
    };
    (
        get("hp"),
        get("atk"),
        get("def"),
        get("spa"),
        get("spd"),
        get("spe"),
    )
}

fn parse_ivs(
    map: &HashMap<String, u8>,
    fallback: &HashMap<String, u8>,
) -> (u8, u8, u8, u8, u8, u8) {
    let get = |k: &str| {
        map.get(k)
            .or_else(|| fallback.get(k))
            .copied()
            .unwrap_or(31)
    };
    (
        get("hp"),
        get("atk"),
        get("def"),
        get("spa"),
        get("spd"),
        get("spe"),
    )
}

#[inline]
fn calc_hp(base: i16, iv: u8, ev: u8, level: i8) -> i16 {
    if base == 1 {
        return 1; // Shedinja
    }
    let l = level as i32;
    (((2 * base as i32 + iv as i32 + ev as i32 / 4) * l) / 100 + l + 10) as i16
}

#[inline]
fn calc_stat(base: i16, iv: u8, ev: u8, level: i8) -> i16 {
    let l = level as i32;
    (((2 * base as i32 + iv as i32 + ev as i32 / 4) * l) / 100 + 5) as i16
}

impl RandbatsData {
    pub fn load_default() -> Self {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        Self::load_from_dir(&dir)
    }

    pub fn load_from_dir(dir: &Path) -> Self {
        let rb: BTreeMap<String, RawRandbatSpecies> = serde_json::from_str(
            &fs::read_to_string(dir.join("gen9randombattle.json")).expect("read randbats"),
        )
        .expect("parse randbats");
        let pd: HashMap<String, RawDexEntry> = serde_json::from_str(
            &fs::read_to_string(dir.join("pokedex.json")).expect("read pokedex"),
        )
        .expect("parse pokedex");
        let mv: HashMap<String, RawMoveMeta> =
            serde_json::from_str(&fs::read_to_string(dir.join("moves.json")).expect("read moves"))
                .expect("parse moves");

        let mut move_max_pp = HashMap::new();
        for (k, meta) in &mv {
            if let Ok(ch) = Choices::from_str(k)
                && ch != Choices::NONE
            {
                let max_pp = (meta.pp.max(1) as i32 * 8 / 5).min(64) as i8;
                move_max_pp.insert(ch as i16, max_pp);
            }
        }

        let mut next_vid: i32 = 1;
        let mut species_vocab = HashMap::new();
        let mut move_vocab = HashMap::new();
        let mut ability_vocab = HashMap::new();
        let mut item_vocab = HashMap::new();
        let mut type_vocab = HashMap::new();
        let mut remapped_missing_items = 0usize;

        let mut species = Vec::with_capacity(rb.len());
        let mut by_name = HashMap::with_capacity(rb.len());

        for (raw_name, raw_sp) in rb {
            let key = norm(&raw_name);
            let Ok(pname) = PokemonName::from_str(&key) else {
                continue;
            };
            if pname == PokemonName::NONE {
                continue;
            }
            let Some(dex) = pd.get(&key) else {
                continue;
            };
            let Some(bs) = dex.base_stats.as_ref() else {
                continue;
            };
            let t0 = dex
                .types
                .first()
                .map(|s| parse_type(s))
                .unwrap_or(PokemonType::NORMAL);
            let t1 = dex
                .types
                .get(1)
                .map(|s| parse_type(s))
                .unwrap_or(PokemonType::TYPELESS);
            let mut roles = Vec::new();

            let role_iter: Vec<RawRandbatRole> = if raw_sp.roles.is_empty() {
                Vec::new()
            } else {
                raw_sp.roles.into_values().collect()
            };
            for r in role_iter {
                let raw_ab = if r.abilities.is_empty() {
                    &raw_sp.abilities
                } else {
                    &r.abilities
                };
                let raw_it = if r.items.is_empty() {
                    &raw_sp.items
                } else {
                    &r.items
                };
                let abilities: Vec<Abilities> = raw_ab
                    .iter()
                    .filter_map(|s| Abilities::from_str(&norm(s)).ok())
                    .collect();
                let items: Vec<Items> = raw_it
                    .iter()
                    .map(|s| parse_item_checked(s, &mut remapped_missing_items))
                    .collect();
                let tera_types: Vec<PokemonType> =
                    r.tera_types.iter().map(|s| parse_type(s)).collect();
                let moves: Vec<Choices> = r
                    .moves
                    .iter()
                    .filter_map(|s| Choices::from_str(&norm(s)).ok())
                    .filter(|&c| c != Choices::NONE && MOVES.contains_key(&c))
                    .collect();
                if moves.len() < 4 {
                    continue;
                }
                for &m in &moves {
                    move_vocab.entry(m as i16).or_insert_with(|| {
                        let v = next_vid;
                        next_vid += 1;
                        v
                    });
                }
                for &a in &abilities {
                    ability_vocab.entry(a as i16).or_insert_with(|| {
                        let v = next_vid;
                        next_vid += 1;
                        v
                    });
                }
                for &it in &items {
                    item_vocab.entry(it as i16).or_insert_with(|| {
                        let v = next_vid;
                        next_vid += 1;
                        v
                    });
                }
                for &tt in &tera_types {
                    type_vocab.entry(tt as u8).or_insert_with(|| {
                        let v = next_vid;
                        next_vid += 1;
                        v
                    });
                }
                roles.push(RoleSpec {
                    abilities: if abilities.is_empty() {
                        vec![Abilities::NONE]
                    } else {
                        abilities
                    },
                    items: if items.is_empty() {
                        vec![Items::NONE]
                    } else {
                        items
                    },
                    tera_types: if tera_types.is_empty() {
                        vec![t0]
                    } else {
                        tera_types
                    },
                    moves,
                    evs: parse_evs(&r.evs, &raw_sp.evs),
                    ivs: parse_ivs(&r.ivs, &raw_sp.ivs),
                });
            }
            if roles.is_empty() {
                continue;
            }
            species_vocab.entry(pname as i16).or_insert_with(|| {
                let v = next_vid;
                next_vid += 1;
                v
            });
            for tt in [t0, t1] {
                type_vocab.entry(tt as u8).or_insert_with(|| {
                    let v = next_vid;
                    next_vid += 1;
                    v
                });
            }
            let idx = species.len();
            by_name.insert(pname as i16, idx);
            species.push(SpeciesSpec {
                name: pname,
                dex_num: dex.num,
                level: raw_sp.level,
                types: (t0, t1),
                base_stats: (bs.hp, bs.atk, bs.def, bs.spa, bs.spd, bs.spe),
                weight_kg: dex.weightkg.max(0.1),
                roles,
            });
        }
        for &forme in TRANSFORMED_FORMES {
            species_vocab.entry(forme as i16).or_insert_with(|| {
                let v = next_vid;
                next_vid += 1;
                v
            });
        }
        let vocab_used = next_vid as usize;
        assert!(
            vocab_used < VOCAB_SIZE,
            "dense vocab overflow: {vocab_used} >= {VOCAB_SIZE}"
        );
        Self {
            species,
            by_name,
            move_max_pp,
            species_vocab,
            move_vocab,
            ability_vocab,
            item_vocab,
            type_vocab,
            vocab_used,
            remapped_missing_items,
        }
    }

    pub fn make_move(&self, id: Choices) -> Move {
        let choice = MOVES.get(&id).cloned().unwrap_or_default();
        let pp = self.move_max_pp.get(&(id as i16)).copied().unwrap_or(16);
        Move {
            id,
            disabled: false,
            pp,
            choice,
        }
    }

    pub fn sample_pokemon(
        &self,
        spec: &SpeciesSpec,
        required_moves: &[Choices],
        rng: &mut SplitMix64,
    ) -> Pokemon {
        self.sample_pokemon_with_evidence(spec, required_moves, None, None, None, rng)
    }

    /// Joint Bayesian `RoleSpec` sampling with graceful priority-ordered relaxation:
    /// 1. Match all present `(moves, tera, ability, original_item)`.
    /// 2. Relax `original_item`.
    /// 3. Relax `ability`.
    /// 4. Match `required_moves` only.
    /// 5. Uniform over `spec.roles`.
    pub fn sample_pokemon_with_evidence(
        &self,
        spec: &SpeciesSpec,
        required_moves: &[Choices],
        revealed_tera: Option<PokemonType>,
        revealed_ability: Option<Abilities>,
        revealed_original_item: Option<Items>,
        rng: &mut SplitMix64,
    ) -> Pokemon {
        let matches_moves = |r: &RoleSpec| required_moves.iter().all(|m| r.moves.contains(m));
        let matches_tera = |r: &RoleSpec| revealed_tera.is_none_or(|t| r.tera_types.contains(&t));
        let matches_ab = |r: &RoleSpec| revealed_ability.is_none_or(|a| r.abilities.contains(&a));
        let matches_item =
            |r: &RoleSpec| revealed_original_item.is_none_or(|it| r.items.contains(&it));

        let pick_matching = |want_t: bool, want_a: bool, want_i: bool| -> Vec<&RoleSpec> {
            spec.roles
                .iter()
                .filter(|r| {
                    matches_moves(r)
                        && (!want_t || matches_tera(r))
                        && (!want_a || matches_ab(r))
                        && (!want_i || matches_item(r))
                })
                .collect()
        };

        let matching = {
            let m1 = pick_matching(true, true, true);
            if !m1.is_empty() {
                m1
            } else {
                let m2 = pick_matching(true, true, false);
                if !m2.is_empty() {
                    m2
                } else {
                    let m3 = pick_matching(true, false, false);
                    if !m3.is_empty() {
                        m3
                    } else {
                        pick_matching(false, false, false)
                    }
                }
            }
        };
        let role = if !matching.is_empty() {
            matching[rng.gen_range(matching.len())]
        } else {
            &spec.roles[rng.gen_range(spec.roles.len())]
        };
        let ability = revealed_ability
            .filter(|a| role.abilities.contains(a))
            .unwrap_or_else(|| role.abilities[rng.gen_range(role.abilities.len())]);
        let item = revealed_original_item
            .filter(|it| role.items.contains(it))
            .unwrap_or_else(|| role.items[rng.gen_range(role.items.len())]);
        let tera_type = revealed_tera
            .filter(|t| role.tera_types.contains(t))
            .unwrap_or_else(|| role.tera_types[rng.gen_range(role.tera_types.len())]);

        let mut picked: Vec<Choices> = Vec::with_capacity(4);
        for &m in required_moves {
            if picked.len() < 4 && !picked.contains(&m) {
                picked.push(m);
            }
        }
        let mut pool: Vec<Choices> = role
            .moves
            .iter()
            .copied()
            .filter(|m| !picked.contains(m))
            .collect();
        while picked.len() < 4 && !pool.is_empty() {
            let i = rng.gen_range(pool.len());
            picked.push(pool.swap_remove(i));
        }
        while picked.len() < 4 {
            picked.push(Choices::NONE);
        }

        let (bh, ba, bd, bsa, bsd, bsp) = spec.base_stats;
        let (eh, ea, ed, esa, esd, esp) = role.evs;
        let (ih, ia, id, isa, isd, isp) = role.ivs;
        let maxhp = calc_hp(bh, ih, eh, spec.level);

        Pokemon {
            id: spec.name,
            level: spec.level,
            types: spec.types,
            base_types: spec.types,
            hp: maxhp,
            maxhp,
            ability,
            base_ability: ability,
            item,
            nature: PokemonNature::SERIOUS,
            evs: role.evs,
            attack: calc_stat(ba, ia, ea, spec.level),
            defense: calc_stat(bd, id, ed, spec.level),
            special_attack: calc_stat(bsa, isa, esa, spec.level),
            special_defense: calc_stat(bsd, isd, esd, spec.level),
            speed: calc_stat(bsp, isp, esp, spec.level),
            status: PokemonStatus::NONE,
            rest_turns: 0,
            sleep_turns: 0,
            weight_kg: spec.weight_kg,
            mega_evolved: false,
            terastallized: false,
            tera_type,
            moves: PokemonMoves {
                m0: self.make_move(picked[0]),
                m1: self.make_move(picked[1]),
                m2: self.make_move(picked[2]),
                m3: self.make_move(picked[3]),
            },
        }
    }

    pub fn sample_team(&self, rng: &mut SplitMix64) -> [Pokemon; 6] {
        let mut used_dex = HashSet::with_capacity(6);
        let mut team: Vec<Pokemon> = Vec::with_capacity(6);
        while team.len() < 6 {
            let spec = &self.species[rng.gen_range(self.species.len())];
            if used_dex.insert(spec.dex_num) {
                team.push(self.sample_pokemon(spec, &[], rng));
            }
        }
        team.try_into().expect("6 pokemon")
    }

    pub fn max_pp_of(&self, ch: Choices) -> f32 {
        self.move_max_pp
            .get(&(ch as i16))
            .copied()
            .unwrap_or(16)
            .max(1) as f32
    }

    pub fn move_cat_idx(cat: &MoveCategory) -> usize {
        match cat {
            MoveCategory::Physical => 0,
            MoveCategory::Special => 1,
            _ => 2,
        }
    }
}
