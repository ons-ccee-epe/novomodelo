//! Reasons a generic-constraint expression is rejected.

use std::fmt;

use novomodelo_core::EntityId;

/// How a rejected token reads in a message.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenDescription {
    /// A numeric literal, as written.
    Number(String),
    /// A variable or function name.
    Name(String),
    /// A `@name` reference; holds the name without the `@`.
    Parameter(String),
    /// An operator or punctuation, as written.
    Symbol(String),
}

impl fmt::Display for TokenDescription {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(text) => write!(f, "number {text}"),
            Self::Name(name) => write!(f, "name \"{name}\""),
            Self::Parameter(name) => write!(f, "parameter \"@{name}\""),
            Self::Symbol(text) => write!(f, "'{text}'"),
        }
    }
}

/// What a data term reads, which a scalar parameter cannot read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataRead {
    /// The capacity of a plant.
    PlantCapacity,
    /// A scenario value.
    ScenarioData,
}

impl fmt::Display for DataRead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::PlantCapacity => "a plant capacity",
            Self::ScenarioData => "scenario data",
        })
    }
}

/// A rejection of an expression; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ExpressionReason {
    /// `&` or `|` where `and` or `or` joins comparisons.
    UnexpectedJoinCharacter {
        /// The rejected character.
        ch: char,
        /// Its character index in the expression.
        position: usize,
        /// The keyword the character stands for: `and` or `or`.
        keyword: &'static str,
    },
    /// A `@` that no identifier follows.
    AtWithoutIdentifier {
        /// The character index of the `@`.
        position: usize,
    },
    /// A numeric literal that does not parse.
    InvalidNumberLiteral {
        /// The literal, as written.
        text: String,
        /// Its first character index in the expression.
        position: usize,
    },
    /// A numeric literal that overflows to infinity.
    NonFiniteLiteral {
        /// The literal, as written.
        text: String,
    },
    /// A character that is no part of the expression language.
    UnexpectedCharacter {
        /// The rejected character.
        ch: char,
        /// Its character index in the expression.
        position: usize,
    },
    /// A comparison chained onto another or onto a complete condition.
    ChainedComparison,
    /// An expression without a token.
    EmptyExpression,
    /// A token after a complete condition.
    UnexpectedAfterCondition {
        /// The rejected token.
        token: TokenDescription,
    },
    /// A token where a comparison operator is required.
    UnexpectedInsteadOfComparison {
        /// The rejected token.
        token: TokenDescription,
    },
    /// The end of the expression where a comparison operator is required.
    ExpectedComparison,
    /// A second relational operator in one expression.
    SecondRelationalOperator,
    /// A bare `<` or `>` in a constraint expression.
    BareComparison {
        /// The operator, as written.
        op: String,
    },
    /// A token after a complete expression.
    UnexpectedAfterExpression {
        /// The rejected token.
        token: TokenDescription,
    },
    /// The end of the expression where an operand is required.
    ExpectedOperand,
    /// A variable name that no `(` follows.
    ExpectedOpenParenthesis {
        /// The variable name.
        name: String,
    },
    /// An opening parenthesis that is never closed.
    MissingClosingParenthesis,
    /// Nesting beyond the parser's bound.
    NestingTooDeep {
        /// The deepest nesting accepted.
        max: usize,
    },
    /// A relational operator inside parentheses.
    RelationalNotAtTopLevel,
    /// A token the grammar does not accept at that point.
    UnexpectedToken {
        /// The rejected token.
        token: TokenDescription,
    },
    /// An `if()` call without exactly three arguments.
    IfArity,
    /// A bus pair that more than one line connects.
    PairSharedByLines {
        /// The source bus of the pair.
        source_bus: EntityId,
        /// The target bus of the pair.
        target_bus: EntityId,
    },
    /// A bus pair that no line connects.
    NoLineForPair {
        /// The source bus of the pair.
        source_bus: EntityId,
        /// The target bus of the pair.
        target_bus: EntityId,
    },
    /// A block argument on `anticipated_decision`, a stage-level scalar.
    AnticipatedDecisionBlock {
        /// The thermal plant read by the call.
        entity_id: EntityId,
    },
    /// A call of a name that is no LP variable.
    UnknownVariable {
        /// The name, as written.
        name: String,
    },
    /// A block argument on a stage-only variable.
    BlockArgumentRejected {
        /// The variable name.
        name: String,
    },
    /// A `bus=` argument on a variable that takes none.
    BusSelectorRejected {
        /// The variable name.
        name: String,
    },
    /// An id argument that is no non-negative integer.
    ArgumentNotNonNegativeInteger {
        /// The argument: `entity_id`, `block_id` or `bus_id`.
        argument: &'static str,
        /// The value, as parsed.
        value: f64,
        /// The variable name.
        name: String,
    },
    /// A call without arguments.
    EmptyArgumentList {
        /// The variable name.
        name: String,
    },
    /// A named first argument where the entity id is required.
    EntityIdExpected {
        /// The variable name.
        name: String,
    },
    /// A block argument after the `bus=` argument.
    BlockAfterBus {
        /// The variable name.
        name: String,
    },
    /// A second block argument.
    RepeatedBlockArgument {
        /// The variable name.
        name: String,
    },
    /// A second `bus=` argument.
    RepeatedBusArgument {
        /// The variable name.
        name: String,
    },
    /// The bus-pair form after a positional argument.
    PairFormAfterPositional {
        /// The variable name.
        name: String,
    },
    /// A named argument other than `bus=`.
    UnknownNamedArgument {
        /// The argument name, as written.
        key: String,
        /// The variable name.
        name: String,
    },
    /// A data term where an LP variable is required.
    DataTermNotVariable {
        /// The data term name.
        name: String,
    },
    /// A name that is no data term where one is required.
    NotADataTerm {
        /// The name, as written.
        name: String,
    },
    /// A data term in a scalar-parameter body.
    ScalarParameterCannotRead {
        /// The data term name.
        name: String,
        /// What the term reads.
        read: DataRead,
    },
    /// A data term that has no scalar-parameter id.
    DataTermWithoutId {
        /// The data term name.
        name: String,
    },
    /// The bus-pair form on a name other than `line_exchange` and `line_flow`.
    PairFormNotAccepted {
        /// The variable name.
        name: String,
    },
    /// A bus-pair argument that is neither `source_bus=` nor `target_bus=`.
    PairFormKeyExpected {
        /// The variable name.
        name: String,
    },
    /// A bus of the pair that is no non-negative integer.
    PairBusNotNonNegativeInteger {
        /// The argument: `source_bus` or `target_bus`.
        key: &'static str,
        /// The value, as parsed.
        value: f64,
        /// The variable name.
        name: String,
    },
    /// A bus of the pair given twice.
    RepeatedPairArgument {
        /// The argument: `source_bus` or `target_bus`.
        key: &'static str,
        /// The variable name.
        name: String,
    },
    /// A bus-pair call without both buses.
    PairFormIncomplete {
        /// The variable name.
        name: String,
    },
    /// A relational operator in the body of a named expression.
    RelationalInNamedExpression,
    /// A relational operator in the body of a scalar parameter.
    RelationalInScalarExpression,
    /// An `if()` in an activation condition.
    IfInActivationCondition,
    /// Scalar-parameter ids exhausted before the `if()` selectors of a constraint.
    NoRoomForIfSelectors,
    /// An LP variable in the condition of an `if()`.
    IfConditionReadsVariable,
    /// A `@name` that is neither a scalar parameter nor a named expression.
    UnknownName {
        /// The name, without the `@`.
        name: String,
    },
    /// A product or division that reaches an LP variable through a named expression.
    NotLinearThroughNamed {
        /// The product or division refusal.
        inner: Box<ExpressionReason>,
        /// The named expression, without the `@`.
        name: String,
        /// The position of the named expression in the `expressions` array.
        index: usize,
    },
    /// An `if()` in a context that has no selectors.
    IfNotSupportedHere,
    /// An LP variable in a condition.
    ConditionReadsVariable,
    /// The branches of an `if()` that differ beyond constants and data.
    BranchesDiffer,
    /// A plant capacity that multiplies or divides an LP variable.
    CapacityScalesVariable,
    /// A plant capacity in a condition.
    CapacityInCondition,
    /// A `@name` in a scalar-parameter body that no scalar parameter declares.
    UnknownScalarParameter {
        /// The name, without the `@`.
        name: String,
    },
    /// An LP variable in the body of a scalar parameter.
    VariableInScalarExpression,
    /// A product of two expressions that read LP variables.
    ProductOfVariables,
    /// A division by an expression that reads LP variables.
    DivisionByVariable,
    /// A refusal met while composing a named expression into a constraint.
    ComposingNamed {
        /// The refusal of the named expression's body.
        inner: Box<ExpressionReason>,
        /// The named expression, without the `@`.
        name: String,
        /// The position of the named expression in the `expressions` array.
        index: usize,
    },
    /// A reference that expands beyond the bound on coefficient operations.
    NamedReferenceTooLarge {
        /// The named expression, without the `@`.
        name: String,
        /// The most coefficient operations accepted.
        max: usize,
    },
    /// An expression that expands beyond the bound on coefficient operations.
    ExpressionTooLarge {
        /// The most coefficient operations accepted.
        max: usize,
    },
    /// A named expression that references itself.
    NamedExpressionCycle,
    /// A literal fold that is not finite.
    NonFiniteValue {
        /// The value, as folded.
        value: f64,
    },
    /// A division by a literal zero.
    DivisionByZero,
}

impl fmt::Display for ExpressionReason {
    // RATIONALE: one arm per variant, so a new variant fails to compile here.
    #[allow(clippy::too_many_lines)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedJoinCharacter {
                ch,
                position,
                keyword,
            } => write!(
                f,
                "unexpected character '{ch}' at position {position}; conditions join \
                 comparisons with '{keyword}'"
            ),
            Self::AtWithoutIdentifier { position } => {
                write!(
                    f,
                    "@ must be followed by an identifier at position {position}"
                )
            }
            Self::InvalidNumberLiteral { text, position } => {
                write!(
                    f,
                    "invalid number literal \"{text}\" at position {position}"
                )
            }
            Self::NonFiniteLiteral { text } => {
                write!(f, "numeric literal {text} is not finite")
            }
            Self::UnexpectedCharacter { ch, position } => {
                write!(f, "unexpected character '{ch}' at position {position}")
            }
            Self::ChainedComparison => f.write_str(
                "a comparison relates exactly two expressions; join comparisons with 'and' or 'or'",
            ),
            Self::EmptyExpression => f.write_str("expression must not be empty"),
            Self::UnexpectedAfterCondition { token } => {
                write!(f, "unexpected {token} after a complete condition")
            }
            Self::UnexpectedInsteadOfComparison { token } => write!(
                f,
                "unexpected {token}; expected a comparison operator (<, <=, >, >=, ==)"
            ),
            Self::ExpectedComparison => {
                f.write_str("expected a comparison operator (<, <=, >, >=, ==)")
            }
            Self::SecondRelationalOperator => f.write_str(
                "a generic constraint expression carries at most one relational operator (<=, \
                 >=, ==); an inline double-relational range is not supported — split into two \
                 constraints",
            ),
            Self::BareComparison { op } => write!(
                f,
                "bare '{op}' is not a valid operator in a constraint expression; use '{op}=' \
                 for a relational bound"
            ),
            Self::UnexpectedAfterExpression { token } => {
                write!(f, "unexpected {token} after a complete expression")
            }
            Self::ExpectedOperand => f.write_str("expected an operand"),
            Self::ExpectedOpenParenthesis { name } => {
                write!(f, "expected '(' after variable name \"{name}\"")
            }
            Self::MissingClosingParenthesis => f.write_str("missing closing parenthesis"),
            Self::NestingTooDeep { max } => {
                write!(f, "expression nests deeper than {max} levels")
            }
            Self::RelationalNotAtTopLevel => {
                f.write_str("a relational operator is only allowed at the top level")
            }
            Self::UnexpectedToken { token } => write!(f, "unexpected {token}"),
            Self::IfArity => {
                f.write_str("if() takes exactly three arguments: a condition and two expressions")
            }
            Self::PairSharedByLines {
                source_bus,
                target_bus,
            } => write!(
                f,
                "buses {source_bus} and {target_bus} are connected by more than one line, so \
                 (source_bus={source_bus}, target_bus={target_bus}) does not identify a single \
                 line; reference the intended line by its id, or sum the lines with a named \
                 expression"
            ),
            Self::NoLineForPair {
                source_bus,
                target_bus,
            } => write!(
                f,
                "no line connects buses source_bus={source_bus} and target_bus={target_bus}"
            ),
            Self::AnticipatedDecisionBlock { entity_id } => write!(
                f,
                "variable \"anticipated_decision\" is a stage-level scalar and does not accept a \
                 block_id — write \"anticipated_decision({entity_id})\", not \
                 \"anticipated_decision({entity_id}, ...)\""
            ),
            Self::UnknownVariable { name } => write!(
                f,
                "unknown variable name \"{name}\": not a recognised LP variable name"
            ),
            Self::BlockArgumentRejected { name } => {
                write!(f, "variable \"{name}\" does not accept a block argument")
            }
            Self::BusSelectorRejected { name } => write!(
                f,
                "variable \"{name}\" does not accept a bus selector; only \"hydro_turbined\" and \
                 \"hydro_generation\" accept a \"bus=\" argument"
            ),
            Self::ArgumentNotNonNegativeInteger {
                argument,
                value,
                name,
            } => write!(
                f,
                "{argument} must be a non-negative integer, got {value} in variable \"{name}\""
            ),
            Self::EmptyArgumentList { name } => {
                write!(f, "variable \"{name}\" has an empty argument list")
            }
            Self::EntityIdExpected { name } => {
                write!(f, "expected integer entity_id in variable \"{name}\"")
            }
            Self::BlockAfterBus { name } => write!(
                f,
                "positional block argument must precede the named \"bus=\" argument in variable \
                 \"{name}\""
            ),
            Self::RepeatedBlockArgument { name } => {
                write!(f, "repeated block argument in variable \"{name}\"")
            }
            Self::RepeatedBusArgument { name } => {
                write!(f, "repeated \"bus=\" argument in variable \"{name}\"")
            }
            Self::PairFormAfterPositional { name } => write!(
                f,
                "the (source_bus=, target_bus=) pair form is only accepted on \"line_exchange\" or \
                 \"line_flow\" as its sole argument, e.g. \
                 \"line_exchange(source_bus=3, target_bus=7)\"; it cannot follow a positional \
                 argument in \"{name}\""
            ),
            Self::UnknownNamedArgument { key, name } => write!(
                f,
                "unknown named argument \"{key}\" in variable \"{name}\": only \"bus\" is supported"
            ),
            Self::DataTermNotVariable { name } => {
                write!(f, "\"{name}\" is a data term, not an LP variable")
            }
            Self::NotADataTerm { name } => write!(f, "\"{name}\" is not a data term"),
            Self::ScalarParameterCannotRead { name, read } => write!(
                f,
                "\"{name}\" reads {read}, which a scalar parameter cannot read"
            ),
            Self::DataTermWithoutId { name } => {
                write!(f, "data term \"{name}\" has no parameter id")
            }
            Self::PairFormNotAccepted { name } => write!(
                f,
                "the (source_bus=, target_bus=) pair form addresses a line by its endpoint buses \
                 and is only accepted on \"line_exchange\" or \"line_flow\", not \"{name}\""
            ),
            Self::PairFormKeyExpected { name } => write!(
                f,
                "expected \"source_bus\" or \"target_bus\" in \"{name}\" pair form; write \
                 \"{name}(source_bus=X, target_bus=Y)\""
            ),
            Self::PairBusNotNonNegativeInteger { key, value, name } => write!(
                f,
                "{key} must be a non-negative integer, got {value} in \"{name}\""
            ),
            Self::RepeatedPairArgument { key, name } => {
                write!(f, "repeated \"{key}=\" argument in \"{name}\"")
            }
            Self::PairFormIncomplete { name } => write!(
                f,
                "the \"{name}\" pair form requires both \"source_bus=\" and \"target_bus=\"; \
                 write \"{name}(source_bus=X, target_bus=Y)\""
            ),
            Self::RelationalInNamedExpression => {
                f.write_str("a named expression cannot contain a relational operator")
            }
            Self::RelationalInScalarExpression => {
                f.write_str("a scalar-parameter expression cannot contain a relational operator")
            }
            Self::IfInActivationCondition => f.write_str("an activation condition cannot use if()"),
            Self::NoRoomForIfSelectors => f.write_str(
                "the scalar-parameter ids leave no room for the if() selectors of this constraint",
            ),
            Self::IfConditionReadsVariable => {
                f.write_str("an if() condition may read only data, not an LP variable")
            }
            Self::UnknownName { name } => write!(
                f,
                "unknown name \"@{name}\": no scalar parameter or named expression with this \
                 name was declared"
            ),
            Self::NotLinearThroughNamed { inner, name, index } => write!(
                f,
                "{inner} (\"@{name}\" is the named expression at expressions[{index}], which \
                 contains LP variables)"
            ),
            Self::IfNotSupportedHere => {
                f.write_str("`if()` is not supported in this expression context")
            }
            Self::ConditionReadsVariable => {
                f.write_str("a condition may read only data, not an LP variable")
            }
            Self::BranchesDiffer => {
                f.write_str("the branches of if() may differ only in constants and data")
            }
            Self::CapacityScalesVariable => f.write_str(
                "hydro_availability cannot scale an LP variable: a plant capacity moves only into \
                 the bounds",
            ),
            Self::CapacityInCondition => f.write_str(
                "a condition cannot read hydro_availability: it is the capacity of a plant, \
                 resolved per stage and block, not a scenario value",
            ),
            Self::UnknownScalarParameter { name } => write!(
                f,
                "unknown scalar parameter \"@{name}\"; a named expression cannot appear in a \
                 scalar-parameter expression"
            ),
            Self::VariableInScalarExpression => {
                f.write_str("an LP variable cannot appear in a scalar-parameter expression")
            }
            Self::ProductOfVariables => f.write_str("product of LP variables is not linear"),
            Self::DivisionByVariable => {
                f.write_str("division by an expression containing LP variables")
            }
            Self::ComposingNamed { inner, name, index } => write!(
                f,
                "{inner} (composing \"@{name}\", the named expression at expressions[{index}])"
            ),
            Self::NamedReferenceTooLarge { name, max } => write!(
                f,
                "named-expression reference \"@{name}\" expands to more than {max} coefficient \
                 operations; this indicates an exponential reference pattern (e.g. a doubling \
                 chain \"@e = @prev + @prev\")"
            ),
            Self::ExpressionTooLarge { max } => {
                write!(
                    f,
                    "expression expands to more than {max} coefficient operations"
                )
            }
            Self::NamedExpressionCycle => f.write_str("named-expression reference cycle detected"),
            Self::NonFiniteValue { value } => {
                write!(f, "evaluates to a non-finite value ({value})")
            }
            Self::DivisionByZero => f.write_str("division by zero"),
        }
    }
}

/// An [`ExpressionReason`] located in the expression source.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpressionFinding {
    /// The source slice the reason points at, printed as written; `None` when the reason is
    /// at the end of the expression.
    pub fragment: Option<String>,
    /// Why the expression is rejected.
    pub reason: ExpressionReason,
}

impl fmt::Display for ExpressionFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.fragment {
            Some(fragment) => write!(f, "`{fragment}`: {}", self.reason),
            None => write!(f, "{} (at the end of the expression)", self.reason),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ExpressionReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        let mut samples = Self::lexer_parser_samples();
        samples.extend(Self::catalog_samples());
        samples.extend(Self::lowering_samples());
        samples
    }

    fn lexer_parser_samples() -> Vec<(&'static str, Self)> {
        let token = || TokenDescription::Name("hydro_generation".to_owned());
        vec![
            (
                "UnexpectedJoinCharacter",
                Self::UnexpectedJoinCharacter {
                    ch: '&',
                    position: 8,
                    keyword: "and",
                },
            ),
            (
                "AtWithoutIdentifier",
                Self::AtWithoutIdentifier { position: 7 },
            ),
            (
                "InvalidNumberLiteral",
                Self::InvalidNumberLiteral {
                    text: "1.2.3".to_owned(),
                    position: 4,
                },
            ),
            (
                "NonFiniteLiteral",
                Self::NonFiniteLiteral {
                    text: "1e999".to_owned(),
                },
            ),
            (
                "UnexpectedCharacter",
                Self::UnexpectedCharacter {
                    ch: '#',
                    position: 2,
                },
            ),
            ("ChainedComparison", Self::ChainedComparison),
            ("EmptyExpression", Self::EmptyExpression),
            (
                "UnexpectedAfterCondition",
                Self::UnexpectedAfterCondition { token: token() },
            ),
            (
                "UnexpectedInsteadOfComparison",
                Self::UnexpectedInsteadOfComparison { token: token() },
            ),
            ("ExpectedComparison", Self::ExpectedComparison),
            ("SecondRelationalOperator", Self::SecondRelationalOperator),
            (
                "BareComparison",
                Self::BareComparison { op: "<".to_owned() },
            ),
            (
                "UnexpectedAfterExpression",
                Self::UnexpectedAfterExpression { token: token() },
            ),
            ("ExpectedOperand", Self::ExpectedOperand),
            (
                "ExpectedOpenParenthesis",
                Self::ExpectedOpenParenthesis {
                    name: "hydro_generation".to_owned(),
                },
            ),
            ("MissingClosingParenthesis", Self::MissingClosingParenthesis),
            ("NestingTooDeep", Self::NestingTooDeep { max: 256 }),
            ("RelationalNotAtTopLevel", Self::RelationalNotAtTopLevel),
            ("UnexpectedToken", Self::UnexpectedToken { token: token() }),
            ("IfArity", Self::IfArity),
        ]
    }

    fn catalog_samples() -> Vec<(&'static str, Self)> {
        let name = || "hydro_generation".to_owned();
        let (source_bus, target_bus) = (EntityId(3), EntityId(7));
        vec![
            (
                "PairSharedByLines",
                Self::PairSharedByLines {
                    source_bus,
                    target_bus,
                },
            ),
            (
                "NoLineForPair",
                Self::NoLineForPair {
                    source_bus,
                    target_bus,
                },
            ),
            (
                "AnticipatedDecisionBlock",
                Self::AnticipatedDecisionBlock {
                    entity_id: EntityId(5),
                },
            ),
            (
                "UnknownVariable",
                Self::UnknownVariable {
                    name: "no_such_term".to_owned(),
                },
            ),
            (
                "BlockArgumentRejected",
                Self::BlockArgumentRejected {
                    name: "hydro_storage".to_owned(),
                },
            ),
            (
                "BusSelectorRejected",
                Self::BusSelectorRejected { name: name() },
            ),
            (
                "ArgumentNotNonNegativeInteger",
                Self::ArgumentNotNonNegativeInteger {
                    argument: "entity_id",
                    value: -1.5,
                    name: name(),
                },
            ),
            (
                "EmptyArgumentList",
                Self::EmptyArgumentList { name: name() },
            ),
            ("EntityIdExpected", Self::EntityIdExpected { name: name() }),
            ("BlockAfterBus", Self::BlockAfterBus { name: name() }),
            (
                "RepeatedBlockArgument",
                Self::RepeatedBlockArgument { name: name() },
            ),
            (
                "RepeatedBusArgument",
                Self::RepeatedBusArgument { name: name() },
            ),
            (
                "PairFormAfterPositional",
                Self::PairFormAfterPositional { name: name() },
            ),
            (
                "UnknownNamedArgument",
                Self::UnknownNamedArgument {
                    key: "unit_group".to_owned(),
                    name: name(),
                },
            ),
            (
                "DataTermNotVariable",
                Self::DataTermNotVariable {
                    name: "bus_load_value".to_owned(),
                },
            ),
            (
                "NotADataTerm",
                Self::NotADataTerm {
                    name: "hydro_generation".to_owned(),
                },
            ),
            (
                "ScalarParameterCannotRead",
                Self::ScalarParameterCannotRead {
                    name: "hydro_availability".to_owned(),
                    read: DataRead::PlantCapacity,
                },
            ),
            (
                "DataTermWithoutId",
                Self::DataTermWithoutId {
                    name: "bus_load_value".to_owned(),
                },
            ),
            (
                "PairFormNotAccepted",
                Self::PairFormNotAccepted { name: name() },
            ),
            (
                "PairFormKeyExpected",
                Self::PairFormKeyExpected {
                    name: "line_flow".to_owned(),
                },
            ),
            (
                "PairBusNotNonNegativeInteger",
                Self::PairBusNotNonNegativeInteger {
                    key: "source_bus",
                    value: 2.5,
                    name: "line_flow".to_owned(),
                },
            ),
            (
                "RepeatedPairArgument",
                Self::RepeatedPairArgument {
                    key: "target_bus",
                    name: "line_flow".to_owned(),
                },
            ),
            (
                "PairFormIncomplete",
                Self::PairFormIncomplete {
                    name: "line_flow".to_owned(),
                },
            ),
        ]
    }

    fn lowering_samples() -> Vec<(&'static str, Self)> {
        let name = || "E".to_owned();
        vec![
            (
                "RelationalInNamedExpression",
                Self::RelationalInNamedExpression,
            ),
            (
                "RelationalInScalarExpression",
                Self::RelationalInScalarExpression,
            ),
            ("IfInActivationCondition", Self::IfInActivationCondition),
            ("NoRoomForIfSelectors", Self::NoRoomForIfSelectors),
            ("IfConditionReadsVariable", Self::IfConditionReadsVariable),
            ("UnknownName", Self::UnknownName { name: name() }),
            (
                "NotLinearThroughNamed",
                Self::NotLinearThroughNamed {
                    inner: Box::new(Self::ProductOfVariables),
                    name: name(),
                    index: 1,
                },
            ),
            ("IfNotSupportedHere", Self::IfNotSupportedHere),
            ("ConditionReadsVariable", Self::ConditionReadsVariable),
            ("BranchesDiffer", Self::BranchesDiffer),
            ("CapacityScalesVariable", Self::CapacityScalesVariable),
            ("CapacityInCondition", Self::CapacityInCondition),
            (
                "UnknownScalarParameter",
                Self::UnknownScalarParameter { name: name() },
            ),
            (
                "VariableInScalarExpression",
                Self::VariableInScalarExpression,
            ),
            ("ProductOfVariables", Self::ProductOfVariables),
            ("DivisionByVariable", Self::DivisionByVariable),
            (
                "ComposingNamed",
                Self::ComposingNamed {
                    inner: Box::new(Self::BranchesDiffer),
                    name: name(),
                    index: 1,
                },
            ),
            (
                "NamedReferenceTooLarge",
                Self::NamedReferenceTooLarge {
                    name: name(),
                    max: 100_000,
                },
            ),
            (
                "ExpressionTooLarge",
                Self::ExpressionTooLarge { max: 100_000 },
            ),
            ("NamedExpressionCycle", Self::NamedExpressionCycle),
            (
                "NonFiniteValue",
                Self::NonFiniteValue {
                    value: f64::INFINITY,
                },
            ),
            ("DivisionByZero", Self::DivisionByZero),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use novomodelo_core::EntityId;

    use super::ExpressionReason::{
        AnticipatedDecisionBlock, ArgumentNotNonNegativeInteger, AtWithoutIdentifier,
        BareComparison, BlockAfterBus, BlockArgumentRejected, BranchesDiffer, BusSelectorRejected,
        CapacityInCondition, CapacityScalesVariable, ChainedComparison, ComposingNamed,
        ConditionReadsVariable, DataTermNotVariable, DataTermWithoutId, DivisionByVariable,
        DivisionByZero, EmptyArgumentList, EmptyExpression, EntityIdExpected, ExpectedComparison,
        ExpectedOpenParenthesis, ExpectedOperand, ExpressionTooLarge, IfArity,
        IfConditionReadsVariable, IfInActivationCondition, IfNotSupportedHere,
        InvalidNumberLiteral, MissingClosingParenthesis, NamedExpressionCycle,
        NamedReferenceTooLarge, NestingTooDeep, NoLineForPair, NoRoomForIfSelectors,
        NonFiniteLiteral, NonFiniteValue, NotADataTerm, NotLinearThroughNamed,
        PairBusNotNonNegativeInteger, PairFormAfterPositional, PairFormIncomplete,
        PairFormKeyExpected, PairFormNotAccepted, PairSharedByLines, ProductOfVariables,
        RelationalInNamedExpression, RelationalInScalarExpression, RelationalNotAtTopLevel,
        RepeatedBlockArgument, RepeatedBusArgument, RepeatedPairArgument,
        ScalarParameterCannotRead, SecondRelationalOperator, UnexpectedAfterCondition,
        UnexpectedAfterExpression, UnexpectedCharacter, UnexpectedInsteadOfComparison,
        UnexpectedJoinCharacter, UnexpectedToken, UnknownName, UnknownNamedArgument,
        UnknownScalarParameter, UnknownVariable, VariableInScalarExpression,
    };
    use super::{DataRead, ExpressionFinding, ExpressionReason, TokenDescription};

    fn name(text: &str) -> TokenDescription {
        TokenDescription::Name(text.to_owned())
    }

    fn variants<'a>(reasons: impl Iterator<Item = &'a ExpressionReason>) -> BTreeSet<String> {
        reasons
            .filter_map(|reason| {
                format!("{reason:?}")
                    .split([' ', '('])
                    .next()
                    .map(str::to_owned)
            })
            .collect()
    }

    #[test]
    fn lexer_parser_display_matches_the_pre_migration_text() {
        let table: [(ExpressionReason, &str); 20] = [
            (
                UnexpectedJoinCharacter {
                    ch: '&',
                    position: 8,
                    keyword: "and",
                },
                "unexpected character '&' at position 8; conditions join comparisons with 'and'",
            ),
            (
                AtWithoutIdentifier { position: 7 },
                "@ must be followed by an identifier at position 7",
            ),
            (
                InvalidNumberLiteral {
                    text: "1.2.3".to_owned(),
                    position: 4,
                },
                "invalid number literal \"1.2.3\" at position 4",
            ),
            (
                NonFiniteLiteral {
                    text: "1e999".to_owned(),
                },
                "numeric literal 1e999 is not finite",
            ),
            (
                UnexpectedCharacter {
                    ch: '#',
                    position: 2,
                },
                "unexpected character '#' at position 2",
            ),
            (
                ChainedComparison,
                "a comparison relates exactly two expressions; join comparisons with 'and' or 'or'",
            ),
            (EmptyExpression, "expression must not be empty"),
            (
                UnexpectedAfterCondition {
                    token: TokenDescription::Number("2".to_owned()),
                },
                "unexpected number 2 after a complete condition",
            ),
            (
                UnexpectedInsteadOfComparison { token: name("x") },
                "unexpected name \"x\"; expected a comparison operator (<, <=, >, >=, ==)",
            ),
            (
                ExpectedComparison,
                "expected a comparison operator (<, <=, >, >=, ==)",
            ),
            (
                SecondRelationalOperator,
                "a generic constraint expression carries at most one relational operator (<=, \
                 >=, ==); an inline double-relational range is not supported — split into two \
                 constraints",
            ),
            (
                BareComparison { op: "<".to_owned() },
                "bare '<' is not a valid operator in a constraint expression; use '<=' for a \
                 relational bound",
            ),
            (
                UnexpectedAfterExpression {
                    token: TokenDescription::Parameter("vazão".to_owned()),
                },
                "unexpected parameter \"@vazão\" after a complete expression",
            ),
            (ExpectedOperand, "expected an operand"),
            (
                ExpectedOpenParenthesis {
                    name: "hydro_generation".to_owned(),
                },
                "expected '(' after variable name \"hydro_generation\"",
            ),
            (MissingClosingParenthesis, "missing closing parenthesis"),
            (
                NestingTooDeep { max: 256 },
                "expression nests deeper than 256 levels",
            ),
            (
                RelationalNotAtTopLevel,
                "a relational operator is only allowed at the top level",
            ),
            (
                UnexpectedToken {
                    token: TokenDescription::Symbol(")".to_owned()),
                },
                "unexpected ')'",
            ),
            (
                IfArity,
                "if() takes exactly three arguments: a condition and two expressions",
            ),
        ];
        assert_eq!(table.len(), ExpressionReason::lexer_parser_samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    // RATIONALE: a literal table with one row per variant, so splitting would scatter the rows.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn catalog_display_matches_the_pre_migration_text() {
        let id = |value| EntityId(value);
        let name = || "hydro_generation".to_owned();
        let table: [(ExpressionReason, &str); 26] = [
            (
                PairSharedByLines {
                    source_bus: id(3),
                    target_bus: id(7),
                },
                "buses 3 and 7 are connected by more than one line, so (source_bus=3, \
                 target_bus=7) does not identify a single line; reference the intended line by \
                 its id, or sum the lines with a named expression",
            ),
            (
                NoLineForPair {
                    source_bus: id(3),
                    target_bus: id(9),
                },
                "no line connects buses source_bus=3 and target_bus=9",
            ),
            (
                AnticipatedDecisionBlock { entity_id: id(5) },
                "variable \"anticipated_decision\" is a stage-level scalar and does not accept \
                 a block_id — write \"anticipated_decision(5)\", not \"anticipated_decision(5, \
                 ...)\"",
            ),
            (
                UnknownVariable {
                    name: "no_such_term".to_owned(),
                },
                "unknown variable name \"no_such_term\": not a recognised LP variable name",
            ),
            (
                BlockArgumentRejected {
                    name: "hydro_storage".to_owned(),
                },
                "variable \"hydro_storage\" does not accept a block argument",
            ),
            (
                BusSelectorRejected { name: name() },
                "variable \"hydro_generation\" does not accept a bus selector; only \
                 \"hydro_turbined\" and \"hydro_generation\" accept a \"bus=\" argument",
            ),
            (
                ArgumentNotNonNegativeInteger {
                    argument: "entity_id",
                    value: -1.5,
                    name: name(),
                },
                "entity_id must be a non-negative integer, got -1.5 in variable \
                 \"hydro_generation\"",
            ),
            (
                ArgumentNotNonNegativeInteger {
                    argument: "block_id",
                    value: 2.0,
                    name: name(),
                },
                "block_id must be a non-negative integer, got 2 in variable \"hydro_generation\"",
            ),
            (
                ArgumentNotNonNegativeInteger {
                    argument: "bus_id",
                    value: -3.0,
                    name: name(),
                },
                "bus_id must be a non-negative integer, got -3 in variable \"hydro_generation\"",
            ),
            (
                EmptyArgumentList { name: name() },
                "variable \"hydro_generation\" has an empty argument list",
            ),
            (
                EntityIdExpected { name: name() },
                "expected integer entity_id in variable \"hydro_generation\"",
            ),
            (
                BlockAfterBus { name: name() },
                "positional block argument must precede the named \"bus=\" argument in variable \
                 \"hydro_generation\"",
            ),
            (
                RepeatedBlockArgument { name: name() },
                "repeated block argument in variable \"hydro_generation\"",
            ),
            (
                RepeatedBusArgument { name: name() },
                "repeated \"bus=\" argument in variable \"hydro_generation\"",
            ),
            (
                PairFormAfterPositional { name: name() },
                "the (source_bus=, target_bus=) pair form is only accepted on \"line_exchange\" \
                 or \"line_flow\" as its sole argument, e.g. \
                 \"line_exchange(source_bus=3, target_bus=7)\"; it cannot follow a positional \
                 argument in \"hydro_generation\"",
            ),
            (
                UnknownNamedArgument {
                    key: "unit_group".to_owned(),
                    name: name(),
                },
                "unknown named argument \"unit_group\" in variable \"hydro_generation\": only \
                 \"bus\" is supported",
            ),
            (
                DataTermNotVariable {
                    name: "bus_load_value".to_owned(),
                },
                "\"bus_load_value\" is a data term, not an LP variable",
            ),
            (
                NotADataTerm { name: name() },
                "\"hydro_generation\" is not a data term",
            ),
            (
                ScalarParameterCannotRead {
                    name: "hydro_availability".to_owned(),
                    read: DataRead::PlantCapacity,
                },
                "\"hydro_availability\" reads a plant capacity, which a scalar parameter cannot \
                 read",
            ),
            (
                ScalarParameterCannotRead {
                    name: "bus_load_value".to_owned(),
                    read: DataRead::ScenarioData,
                },
                "\"bus_load_value\" reads scenario data, which a scalar parameter cannot read",
            ),
            (
                DataTermWithoutId {
                    name: "bus_load_value".to_owned(),
                },
                "data term \"bus_load_value\" has no parameter id",
            ),
            (
                PairFormNotAccepted { name: name() },
                "the (source_bus=, target_bus=) pair form addresses a line by its endpoint buses \
                 and is only accepted on \"line_exchange\" or \"line_flow\", not \
                 \"hydro_generation\"",
            ),
            (
                PairFormKeyExpected {
                    name: "line_flow".to_owned(),
                },
                "expected \"source_bus\" or \"target_bus\" in \"line_flow\" pair form; write \
                 \"line_flow(source_bus=X, target_bus=Y)\"",
            ),
            (
                PairBusNotNonNegativeInteger {
                    key: "source_bus",
                    value: 2.5,
                    name: "line_flow".to_owned(),
                },
                "source_bus must be a non-negative integer, got 2.5 in \"line_flow\"",
            ),
            (
                RepeatedPairArgument {
                    key: "target_bus",
                    name: "line_flow".to_owned(),
                },
                "repeated \"target_bus=\" argument in \"line_flow\"",
            ),
            (
                PairFormIncomplete {
                    name: "line_flow".to_owned(),
                },
                "the \"line_flow\" pair form requires both \"source_bus=\" and \"target_bus=\"; \
                 write \"line_flow(source_bus=X, target_bus=Y)\"",
            ),
        ];
        let sampled = ExpressionReason::catalog_samples();
        assert_eq!(
            variants(table.iter().map(|(reason, _)| reason)),
            variants(sampled.iter().map(|(_, reason)| reason)),
        );
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    // RATIONALE: a literal table with one row per variant, so splitting would scatter the rows.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn lower_display_matches_the_pre_migration_text() {
        let name = || "E".to_owned();
        let table: [(ExpressionReason, &str); 22] = [
            (
                RelationalInNamedExpression,
                "a named expression cannot contain a relational operator",
            ),
            (
                RelationalInScalarExpression,
                "a scalar-parameter expression cannot contain a relational operator",
            ),
            (
                IfInActivationCondition,
                "an activation condition cannot use if()",
            ),
            (
                NoRoomForIfSelectors,
                "the scalar-parameter ids leave no room for the if() selectors of this constraint",
            ),
            (
                IfConditionReadsVariable,
                "an if() condition may read only data, not an LP variable",
            ),
            (
                UnknownName { name: name() },
                "unknown name \"@E\": no scalar parameter or named expression with this name was \
                 declared",
            ),
            (
                NotLinearThroughNamed {
                    inner: Box::new(ProductOfVariables),
                    name: name(),
                    index: 1,
                },
                "product of LP variables is not linear (\"@E\" is the named expression at \
                 expressions[1], which contains LP variables)",
            ),
            (
                IfNotSupportedHere,
                "`if()` is not supported in this expression context",
            ),
            (
                ConditionReadsVariable,
                "a condition may read only data, not an LP variable",
            ),
            (
                BranchesDiffer,
                "the branches of if() may differ only in constants and data",
            ),
            (
                CapacityScalesVariable,
                "hydro_availability cannot scale an LP variable: a plant capacity moves only into \
                 the bounds",
            ),
            (
                CapacityInCondition,
                "a condition cannot read hydro_availability: it is the capacity of a plant, \
                 resolved per stage and block, not a scenario value",
            ),
            (
                UnknownScalarParameter { name: name() },
                "unknown scalar parameter \"@E\"; a named expression cannot appear in a \
                 scalar-parameter expression",
            ),
            (
                VariableInScalarExpression,
                "an LP variable cannot appear in a scalar-parameter expression",
            ),
            (ProductOfVariables, "product of LP variables is not linear"),
            (
                DivisionByVariable,
                "division by an expression containing LP variables",
            ),
            (
                ComposingNamed {
                    inner: Box::new(BranchesDiffer),
                    name: name(),
                    index: 1,
                },
                "the branches of if() may differ only in constants and data (composing \"@E\", \
                 the named expression at expressions[1])",
            ),
            (
                NamedReferenceTooLarge {
                    name: name(),
                    max: 100_000,
                },
                "named-expression reference \"@E\" expands to more than 100000 coefficient \
                 operations; this indicates an exponential reference pattern (e.g. a doubling \
                 chain \"@e = @prev + @prev\")",
            ),
            (
                ExpressionTooLarge { max: 100_000 },
                "expression expands to more than 100000 coefficient operations",
            ),
            (
                NamedExpressionCycle,
                "named-expression reference cycle detected",
            ),
            (
                NonFiniteValue {
                    value: f64::INFINITY,
                },
                "evaluates to a non-finite value (inf)",
            ),
            (DivisionByZero, "division by zero"),
        ];
        let sampled = ExpressionReason::lowering_samples();
        assert_eq!(
            variants(table.iter().map(|(reason, _)| reason)),
            variants(sampled.iter().map(|(_, reason)| reason)),
        );
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn finding_display_matches_the_diagnostic_render() {
        let fragment = ExpressionFinding {
            fragment: Some("@vazão".to_owned()),
            reason: UnexpectedToken { token: name("x") },
        };
        assert_eq!(fragment.to_string(), "`@vazão`: unexpected name \"x\"");
        let at_end = ExpressionFinding {
            fragment: None,
            reason: ExpectedOperand,
        };
        assert_eq!(
            at_end.to_string(),
            "expected an operand (at the end of the expression)"
        );
    }
}
