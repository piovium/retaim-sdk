// Copyright (C) 2026 Piovium Labs
// SPDX-License-Identifier: MIT

use std::fs;
use std::path::{Path, PathBuf};

fn collect_cpp(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("failed to read vendored cpp directory");
    let mut paths: Vec<PathBuf> = entries.map(|e| e.expect("dir entry").path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_cpp(&path, out);
        } else if path.extension().and_then(|e| e.to_str()) == Some("cpp") {
            out.push(path);
        }
    }
}

fn main() {
    let vendor_root = Path::new("vendor/sts_lightspeed");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(vendor_root.join("include"))
        .include("cpp")
        .opt_level(2)
        .warnings(false)
        .flag_if_supported("-Wno-shift-count-overflow")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-Wno-unused-variable")
        .flag_if_supported("-Wno-sign-compare")
        .flag_if_supported("-Wno-reorder")
        .flag_if_supported("-Wno-switch");

    let mut cpp_files = Vec::new();
    collect_cpp(&vendor_root.join("src/combat"), &mut cpp_files);
    collect_cpp(&vendor_root.join("src/game"), &mut cpp_files);
    cpp_files.push(vendor_root.join("src/sim/search/Action.cpp"));
    cpp_files.push(PathBuf::from("cpp/sts_ffi.cpp"));

    for f in &cpp_files {
        println!("cargo:rerun-if-changed={}", f.display());
        build.file(f);
    }
    println!("cargo:rerun-if-changed=cpp/sts_ffi.h");
    println!("cargo:rerun-if-changed=vendor/sts_lightspeed/include");

    build.compile("sts_lightspeed_ffi");
}
