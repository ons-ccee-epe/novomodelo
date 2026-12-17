use std::collections::BTreeSet;
use std::path::PathBuf;

use super::PT_BR_SOURCES;

#[test]
fn pt_br_delegates_only_number_formatting() {
    for (file, source) in PT_BR_SOURCES {
        let mut in_number_text = false;
        for (index, line) in source.lines().enumerate() {
            if line == "impl NumberText for PtBr {" {
                in_number_text = true;
            } else if line == "}" {
                in_number_text = false;
            } else if !in_number_text {
                assert!(
                    !line.contains("En.") && !line.contains("En::"),
                    "{file}:{}: delegation to En outside `impl NumberText for PtBr`",
                    index + 1
                );
            }
        }
    }
}

#[test]
fn pt_br_text_is_precomposed() {
    for (file, source) in PT_BR_SOURCES {
        assert!(
            !source.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c)),
            "{file} contains a combining accent; write precomposed characters"
        );
    }
}

#[test]
fn pt_br_sources_list_every_catalogue_file() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/i18n");
    let mut on_disk = BTreeSet::new();
    let mut dirs = vec![root.join("pt_br")];
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).expect("the pt-BR catalogue directory is readable") {
            let path = entry.expect("a directory entry is readable").path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let rel = path.strip_prefix(&root).expect("a path under src/i18n");
                on_disk.insert(rel.to_string_lossy().into_owned());
            }
        }
    }
    let listed: BTreeSet<String> = PT_BR_SOURCES
        .iter()
        .map(|(file, _)| (*file).to_owned())
        .collect();
    assert_eq!(
        listed, on_disk,
        "PT_BR_SOURCES and the .rs files under src/i18n/pt_br differ"
    );
}
