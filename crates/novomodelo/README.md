# novomodelo

**Power system optimization in Rust.**

Novomodelo is an ecosystem of Rust crates for power system analysis and optimization.
This umbrella crate does not re-export anything yet. Depend on each crate you need directly:

| Crate                                                           | Purpose                      |
| --------------------------------------------------------------- | ---------------------------- |
| [`novomodelo-core`](https://github.com/ons-ccee-epe/novomodelo/tree/main/crates/novomodelo-core)             | Power system data model      |
| [`novomodelo-io`](https://github.com/ons-ccee-epe/novomodelo/tree/main/crates/novomodelo-io)                 | File parsers and serializers |
| [`novomodelo-stochastic`](https://github.com/ons-ccee-epe/novomodelo/tree/main/crates/novomodelo-stochastic) | Stochastic process models    |
| [`novomodelo-solver`](https://github.com/ons-ccee-epe/novomodelo/tree/main/crates/novomodelo-solver)         | LP/MIP solver abstraction    |
| [`novomodelo-sddp`](https://github.com/ons-ccee-epe/novomodelo/tree/main/crates/novomodelo-sddp)             | SDDP algorithm               |
| [`novomodelo-cli`](https://github.com/ons-ccee-epe/novomodelo/tree/main/crates/novomodelo-cli)               | Command-line interface       |

## Links

| Resource               | URL                                                        |
| ---------------------- | ---------------------------------------------------------- |
| Workspace map          | <https://github.com/ons-ccee-epe/novomodelo/blob/main/ARCHITECTURE.md> |
| Repository             | <https://github.com/ons-ccee-epe/novomodelo>                        |
| Changelog              | <https://github.com/ons-ccee-epe/novomodelo/blob/main/CHANGELOG.md> |

## Status

**Alpha** — API is functional but not yet stable. See the [main repository](https://github.com/ons-ccee-epe/novomodelo) for the current release.

## License

Apache-2.0
