//! Brazilian Portuguese terminal text; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

mod command;
mod error;
mod help;
mod library;
mod number;
mod progress;
mod summary;

use std::fmt::Display;

use novomodelo_core::EntityLabel;
use novomodelo_core::entity_label::EntityKind;

/// The Brazilian Portuguese locale.
#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct PtBr;

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn plural<N: Copy + PartialEq + From<u8>, T>(n: N, one: T, many: T) -> T {
    if n == N::from(1) { one } else { many }
}

pub(crate) const ENTITY_TYPES: &[(&str, &str, &str)] = &[
    ("Hydro", "UHE", "a UHE"),
    ("hydro", "UHE", "a UHE"),
    ("Thermal", "UTE", "a UTE"),
    ("thermal", "UTE", "a UTE"),
    ("Bus", "barramento", "o barramento"),
    ("Line", "linha", "a linha"),
    (
        "NonControllableSource",
        "fonte não despachável",
        "a fonte não despachável",
    ),
    ("PumpingStation", "usina elevatória", "a usina elevatória"),
    (
        "EnergyContract",
        "contrato de energia",
        "o contrato de energia",
    ),
    (
        "GenericConstraint",
        "restrição genérica",
        "a restrição genérica",
    ),
    ("Stage", "estágio", "o estágio"),
    ("stage", "estágio", "o estágio"),
    ("node", "nó", "o nó"),
];

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn entity_type_label(label: &str) -> &str {
    ENTITY_TYPES
        .iter()
        .find(|(known, ..)| *known == label)
        .map_or(label, |(_, term, _)| term)
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
fn entity_type_reference(label: &str) -> &str {
    ENTITY_TYPES
        .iter()
        .find(|(known, ..)| *known == label)
        .map_or(label, |(_, _, term)| term)
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn join_ids(ids: impl IntoIterator<Item = impl Display>) -> String {
    ids.into_iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn cite(label: &EntityLabel) -> String {
    let term = match label.kind() {
        EntityKind::Hydro => "UHE",
        EntityKind::Thermal => "UTE",
        EntityKind::Bus => "barramento",
    };
    label.display_with(term).to_string()
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
pub(super) fn cite_all(labels: &[EntityLabel]) -> String {
    labels.iter().map(cite).collect::<Vec<_>>().join(", ")
}

#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "used only by the inactive locale's methods; compiled so a missing item fails the build"
    )
)]
fn rendered_entity(rendered: &str) -> String {
    rendered.split_once(' ').map_or_else(
        || rendered.to_owned(),
        |(kind, rest)| format!("{} {rest}", entity_type_label(kind)),
    )
}
