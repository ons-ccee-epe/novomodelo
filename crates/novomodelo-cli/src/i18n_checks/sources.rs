use super::pt_br_sources;

#[test]
fn pt_br_delegates_only_number_formatting() {
    for (file, source) in pt_br_sources() {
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
    for (file, source) in pt_br_sources() {
        assert!(
            !source.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c)),
            "{file} contains a combining accent; write precomposed characters"
        );
    }
}
