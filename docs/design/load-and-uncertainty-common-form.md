# Common form of the uncertainty sources: load, non-controllable sources and inflow

> **Status:** Proposal — a target design; the load part ships in v0.24.0 (see §12).

**Situation.** This is a proposal for novomodelo, decided on 2026-11-06 by Rogerio Jose Menezes Alves, and not yet implemented.

- [#1619](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1619) ("Represent the load as an entity, with the bus where it is served") records this document in the novomodelo `docs/design/`, with the Proposal status, and applies the common form to the load first.
- The non-controllable sources (NCS) adopt it in [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622) ("Separate the availability and the stochastic model of the non-controllable sources").
- The inflow adopts it in a future work item that does not exist yet.

**Where it comes from.**

- A reading of novomodelo v0.20.0 (`55a2181e`) and novomodelo-bridge v0.20.0 (`832775b`).
- Runs of the v0.20.0 binary on cases built for this analysis and on the converted decks.

**How to read.**

- The novomodelo paths are relative to `crates/`, and the bridge paths to `src/novomodelo_bridge/`, in those versions.
- The cases built for the analysis are not in a repository. Each work item redoes the evidence on the novomodelo examples and on the decks reconverted with the bridge of its own delivery.
- What was deduced from the code without running it is in §11.

## Result

1. **Each uncertain entity** (the load, the NCS and the hydro) declares its value in one place only:
   - the deterministic one, in a series in `system/`, per entity and stage;
   - the stochastic one, in one of these places:
     - in the model in `scenarios/`, with the center and the standard deviation per entity and stage, plus the dynamics of the class, such as the inflow PAR;
     - in the external scenarios;
     - in both, when the scheme changes between training and simulation.
2. **The series together with the model, or with the external file,** in the same entity is an error.
3. **The block profile is entity data.** It lives in `system/` and applies to the series, to the model and to the external file.
4. **The engine resolves a single effective center in memory.** The LP, the `computed` parameters and the export read from it, and the export writes what the engine used.
5. **The rules are the same in the three classes.** They yield only to the physics of each one: the zero floor of the load, the capacity and the fraction of the NCS, and the PAR of the inflow.
6. **The change comes out bit for bit on the novomodelo examples**, in the load and in the NCS. On the converted decks, the DECOMP load also comes out bit for bit, and the rest is compared by tolerance (§8).

## 1. The problem

Today the value of an uncertain entity lives in different places, depending on the class and on the scenario scheme.

- **Load.**
  - The mean and the standard deviation per bus and stage are in `scenarios/load_seasonal_stats.parquet`.
  - The factor per block is in `scenarios/load_factors.json`.
  - A deterministic load is written as a mean with zero standard deviation.
  - In the DECOMP cases, the converter also copies that mean into every scenario of an external load file.
- **NCS.**
  - The mean fraction and the standard deviation are in `scenarios/non_controllable_stats.parquet`.
  - The factor is in `scenarios/non_controllable_factors.json`.
  - The capacity is in `max_generation_mw`.
  - Every NCS with statistics enters the noise vector, even with zero standard deviation.
- **Inflow.** The PAR, declared in a file or fitted from the history.

The Cobre generalization roadmap ("Beyond SDDP") records this as debt: the load model and the NCS model each split into first-class data (the demand and the renewable availability) and a stochastic model. Stage 2 of that roadmap asks for a test: a case in the reduced form and its equivalent in the full form give equal results, bit for bit, where the full form is degenerate, with order zero and zero standard deviation.

## 2. Why this design

Five designs were compared:

| Design           | Where the center of a stochastic entity lives                          | Why not                                                                                                                                                                                                         |
| ---------------- | ---------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A                | In the series in `system/`, with only the standard deviation in `scenarios/` | The model stops being complete. Under `external`, the series does not enter the realization and would only serve for a divergence warning with a tolerance. For the inflow, it conflicts with the PAR fitted from the history |
| **B, chosen**    | In the model; the series is only for the deterministic entity          | —                                                                                                                                                                                                               |
| C                | In the series, in the three classes, including as the center of the PAR | The PAR fitted from the history has its own center. It is the most expensive design to undo                                                                                                                     |
| D                | In a model file per class, and the series only in a case with no uncertainty | The deterministic entity of a stochastic case would sit in the model with zero standard deviation, and the converted cases would migrate again when the series arrived                                          |
| E                | Only in memory, with one declaration point on disk per class           | It is what B does with the effective center (§4.6)                                                                                                                                                              |

What decided it:

- **No requirement asks for the series to be the center of a stochastic entity.**
  - The roadmap line that seemed to ask for it ("`load_seasonal_stats` ceases to exist") is in the table of a deterministic case.
  - The same table also removes `inflow_seasonal_stats`, and nobody reads that as the end of the PAR.
- **No consumer needs the center in a fixed place of the input**, except the deterministic entity, which has the series.
  - The LP, the `computed` parameters, the tree under `external` and the export can read a center resolved in memory.
  - The bridge dashboard can read the load from the bus output.
- **B is the cheapest to correct if it is wrong** (§9).

## 3. Roles and files

**The names are a proposal.** The roadmap says that every key name that does not exist yet is illustrative, and each work item decides the name of the file it delivers. What stays fixed is the role of each file and what it holds.

| Role                                | File                                                                                                          | Load ([#1619](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1619))                                                            | NCS ([#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622))                                                                                         | Inflow (future work item)                                                                                     |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Entity                              | `system/{entities}.json`                                                                                      | `system/loads.json`: `id`, `name` and `bus_id`, with no type and no operation window | `non_controllable_sources.json`, which already exists; `max_generation_mw` becomes the installed capacity  | `hydros.json`, which already exists                                                                           |
| Attribute over time                 | `constraints/{class}_bounds.parquet`                                                                          | —                                                                               | `ncs_bounds`: the capacity per stage, without `block_id`                                                  | `hydro_bounds`, which already exists                                                                          |
| Series of the deterministic entity  | `system/{class}_series.parquet`: id, `stage_id` and the value                                                 | `value_mw`                                                                      | `availability_factor`, as a fraction                                                                      | `value_m3s`, without `block_id`                                                                               |
| Block profile, entity data          | `system/{class}_block_factors.parquet`: id, `stage_id`, `block_id` and `factor`                               | replaces `load_factors.json`                                                    | replaces `non_controllable_factors.json`                                                                  | has none                                                                                                      |
| Model of the stochastic entity      | `scenarios/{class}_seasonal_stats.parquet`: id, `stage_id`, `mean_…` and `std_…`                              | today's `load_seasonal_stats`, with `load_id` in place of `bus_id`              | today's `non_controllable_stats`, renamed, with `mean_availability_factor` and `std_availability_factor`  | today's `inflow_seasonal_stats`, plus the PAR coefficients and the annual component, or the fit from the history |
| Correlation                         | `scenarios/correlation.json`, which already exists                                                            | the `id` becomes the `load_id`                                                  | already per NCS                                                                                           | already per hydro                                                                                             |
| Scheme                              | `config.json`, `scenario_source.{class}.scheme`, per phase                                                    | already exists                                                                  | already exists                                                                                            | already exists                                                                                                |
| External file                       | `scenarios/external_{class}_scenarios.parquet`: `stage_id`, `scenario_id`, id, optional `block_id` and the value | `load_id` in place of `bus_id`, and `value_mw`                               | `availability_factor`, which already exists                                                               | `value_m3s`; the `block_id` is refused                                                                        |
| Supplied openings                   | `scenarios/noise_openings.parquet`, which already exists                                                      | the load segment becomes that of the loads in the vector                        | follows the new rule on who enters the vector                                                             | does not change                                                                                               |

Notes:

- **The unit is in the column name.** The series and the external file of a class use the same value column, and the model uses `mean_` and `std_` in the same unit. For the NCS, this replaces today's `mean` and `std` columns (`novomodelo-io/src/scenarios/non_controllable_stats.rs:60-61`).
- **The old format is refused**, with a message that points to the new one.
- **The NCS stays as a fraction in the series and in the model**, and the capacity in MW comes from the entity and from `ncs_bounds`. Only the fraction closes bit for bit in both directions. In MW, the round trip `C·(s/C) == s` failed in about 7.7% of the pairs tested.

## 4. The rules

### 4.1 One declaration per entity

- An entity is in the series **or** in the stochastic declaration, which is the model, the external file or both.
- Being in both is an error, with a message that cites the two files.
- The rule is per entity, not per stage. A stochastic entity with zero standard deviation in some stages stays whole in the model, like the first week of a DECOMP.
- Starting as an error is the safe side. Going from error to warning later breaks no file, and going from warning to error would refuse cases that already exist.

### 4.2 Model and external file together

- **The scheme is per phase** (`novomodelo-io/src/config/scenario_source.rs:12`). With generated training and `external` simulation, the entity needs both (`novomodelo-sddp/src/setup/mod.rs:2065-2081`).
- **The opposite does not work.** An entity outside the vector in training cannot be `external` in simulation, because the width of the external file of each phase has to match the training vector (`novomodelo-sddp/src/setup/mod.rs:2156-2186`). That is why the series excludes the external file.
- **With all phases `external`, the external file is the declaration**, and the model is only required where it has an effect:
  - for the inflow with a PAR of order greater than zero, it is required and defines the backward pass (§7.1);
  - for the load, the NCS and the order-zero inflow, it may be missing and, if present, raises a warning (§7.2).
- **No converted case uses different schemes in the phases.** The rule covers a path that the code already accepts.

### 4.3 The model with zero standard deviation is accepted

- It is the degenerate full form that the roadmap compares with the series. All of today's examples are in that form.
- For the load and the NCS, it raises a warning that points to the series.
- The entity stays outside the noise vector (§4.5) and gives the same bits as the series.
- The comparison of the two forms uses 1 opening (§7.3).

### 4.4 No declaration

- **A load with no declaration is an error.**
- **An NCS with no declaration keeps full availability**, a = 1, as happens today without statistics (`novomodelo-io/src/resolution/ncs_bounds.rs:42`).
- **A hydro with no declaration is an error.** Today it comes out with zero inflow, without a warning, and the fix is in [#1624](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1624) ("Warn about or refuse scenario data that today is ignored or zeroed without a warning").
- **Under `external`, the external file counts as a declaration.**

### 4.5 Who enters the noise vector

- **The rule.** The entity enters if it has standard deviation greater than zero in some stage or, under `external`, if it is in the external file. The vector is `[inflow | load | NCS]`, with the load and the NCS in ascending id order.
- **For the load, it is today's rule** (`novomodelo-core/src/model/scenario.rs:388-390`).
- **For the NCS, the rule changes.** Today every NCS with statistics enters, even with zero standard deviation (`novomodelo-core/src/system/mod.rs:470-488`). The change goes in [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622).
- **The inflow is an exception until it adopts the common form**, and every hydro stays in the vector. There are two reasons:
  - the engine uses the position of the hydro in the vector as its index in the PAR (`novomodelo-sddp/src/stochastic/noise.rs:44-53`), so taking a hydro out of the vector is a change to the PAR;
  - taking a hydro out of the first segment would shift all the draws that come after it.
- **The alternative "whoever has a row in the model enters" was refused.** The degenerate model would take a position in the vector and shift the draws of whoever comes after it, and the comparison of the forms would fail in a mixed case.

### 4.6 The effective center, in memory

The effective center is computed per entity, stage and block:

- **Deterministic entity:** the series × the block factor.
- **Generated entity:** the center of the model × the factor, before the floor and the clipping.
- **Under `external`:** the mean of the external file, per block when there is a `block_id`. Without it, the mean of the stage × the factor (`novomodelo-stochastic/src/sampling/external.rs:502-558`).
- **For the NCS:** all of that × the capacity C(t), to get MW.
- **For the inflow:** the unconditional mean of the PAR, with no factor.
  - At order zero under `external`, it is the mean of the external file, because the engine swaps the model for the moments of the sample (`novomodelo-stochastic/src/context.rs:496-512`).
  - At order greater than zero under `external`, it is that of the declared PAR, which is what the backward pass uses (§7.1).
- **With different schemes in the phases:** the training declaration applies, the same one that fixes the vector.

The LP template, the `computed` parameters and the export read from here, and nobody rereads the files.

### 4.7 The export writes what the engine used

With `exports.stochastic` on, the export writes in the same scheme as the input, to serve as a round trip:

- **For the generated entity:** the model that was read.
- **Under `external`:** the moments that the engine took from the external file. Today it writes the input (`novomodelo-sddp/src/policy/orchestration.rs:565-640`). For the load, the fix goes in [#1619](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1619).
- **For the order-zero inflow under `external`:** the mean and the standard deviation of the sample, with order zero.
  - Today the input comes out. In the DECOMP, that is the 1,014 rows of mean 0 and standard deviation 1; without the input file, no row comes out.
  - Reusing that export in an `in_sample` study gives an inflow unrelated to the law that generated the cuts.
  - The fix is [#1623](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1623) ("Export the inflow used when the scenarios are external").
- **For the inflow of order greater than zero under `external`:** the declared PAR, which is what the backward pass used. That is what already comes out today.

No new output with the center per block is added. The bus output already has `load_mw` and `load_mwh` (`novomodelo-io/src/output/schemas.rs:235-236`), and there is no other known consumer.

### 4.8 The profile is entity data

- It applies to the series, to the model and to the external file without `block_id`.
- This fixes by construction a defect of today: under `external`, the NCS without statistics loses the profile (§7.5).

## 5. The common format rules

| Subject               | Rule                                                                                                                                                                                                                                                                                                           |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Keys                  | The entity id and the `stage_id` are the declared ids. The `block_id` is the index of the block within the stage, starting at 0 (`novomodelo-core/src/model/temporal.rs:120-130`)                                                                                                                              |
| Block                 | The stage value is the duration-weighted mean, and the process (center, standard deviation, noise and PAR) is over it. The block value is the stage value × the factor. The factor is ≥ 0, with default 1. By convention, the duration-weighted mean gives 1, which is checked with a warning, a tolerance of 1e-4 and no renormalization |
| `block_id` in the external file | It is optional, as in the `*_bounds`, and the shape is the same in all scenarios of each entity and stage. Mixing rows with and without a block, or a missing block, is an error                                                                                                              |
| Coverage              | The series or the model, when they exist for an entity, cover every stage of the study. Under `external`, every entity present in the external file has a row in every stage and scenario. A gap is an error                                                                                                 |
| Range                 | The load is in [0, ∞), and a negative mean is an error. The NCS is in [0, 1] as a fraction and in [0, C] per block, with the rounding tolerance that [#1592](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1592) ("Tolerate rounding at 1.0 in the availability factor check of the non-controllable plants") decides. The standard deviation is ≥ 0 and finite. In the external file, a value outside the range raises a warning, and the floor or the clipping acts |
| Realization           | Load: `max(μ + σ·η, 0) × f`. NCS: `min(C, (C × clamp(μ + σ·η, 0, 1)) × f)`. Inflow: the PAR. The deterministic entity enters the template with the series: `s × f` for the load and `min(C, (C × a) × f)` for the NCS. With a block row in the external file, the forward pass uses the block value directly |

**These are errors:**

- the old format;
- the series together with the model, or with the external file, in the same entity;
- the load and the hydro with no declaration;
- the `block_id` outside the blocks of the stage, in every table;
- the mixed block shape in the external file;
- the `block_id` in the inflow external file;
- the duplicate key;
- the input value outside the range;
- the lack of coverage, including that of the external file per entity and stage.

**These are warnings:**

- the profile outside the convention;
- the model with zero standard deviation in all stages, pointing to the series;
- with all phases `external`, the model with no effect, in the load, the NCS and the order-zero inflow;
- under `external`, the inflow with a PAR of order greater than zero whose center or standard deviation diverges from the external file (§7.1);
- the series or model row in a stage outside the study. The exception is the pre-study of the inflow, which serves the lags;
- the external file outside the range;
- for the NCS, a block above the capacity, while there is no per-block clipping.

## 6. What is specific to each class

| Class  | Specific                                                                                                                                                                                                                                                  |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Load   | The zero floor. Several loads per bus: the right-hand side of the balance is the sum of the loads of the bus, in `load_id` order, and stochastic loads on the same bus are independent, unless a correlation is declared. There is no default center       |
| NCS    | The capacity C(t) in MW, from the entity and from `ncs_bounds`. The fraction in [0, 1] in the series, in the model and in the external file. The per-block clipping. The default a = 1                                                                      |
| Inflow | The PAR, the lags and the pre-study stages. There is no profile and no block row. Under `external` with order greater than zero, the model is required and defines the backward pass. The inflow is an exception to the vector rule until it adopts the common form |

## 7. Facts that weighed

### 7.1 Under `external`, the inflow with a PAR of order greater than zero uses the declared PAR in the backward pass

- **How the engine does it.**
  - In a finite-horizon graph, only the node with `scenario_id` reads the openings from the external file.
  - The other nodes use the generated tree, cut to the number of scenarios of the external file and transformed by the whole declared PAR (`novomodelo-sddp/src/setup/node_graph.rs:659-669`).
  - Only the order-zero hydros swap the model for the moments of the sample (`novomodelo-stochastic/src/context.rs:496-512`).
- **The effect, in a case built from the `4ree` example**, with a PAR of order 1 and an external file of 10 scenarios.
  - Multiplying only `mean_m3s` by 1.3 left the forward inflows equal up to 7.3e-12.
  - But the final lower bound fell 96%, from 4.917e10 to 2.014e9, and up to 98% in one iteration.
  - `validate` says "Valid case", and `run` warns of nothing.
  - Training ends with the lower bound at 2.01e9 and the upper bound at 8.16e10, a difference of 3,953%. It is not an optimality gap: the lower bound is that of the declared PAR, and the upper bound is the cost of the policy under the law of the external file.
- **The converted cases are not affected.** In the graphs with external columns, like the DECOMP one, the backward pass reads the declared column, and the center of the PAR cancels out (§11). The NEWAVE cases do not use an inflow external file, and the DECOMP ones are of order zero.
- **What goes in, in [#1624](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1624).**
  - A warning when the center or the standard deviation of the PAR diverge from the moments of the external file, per hydro and stage.
  - The threshold is statistical, such as |external mean − center| > k × standard deviation / √n, with n equal to the number of scenarios of the external file, and the standard deviation has a test of its own, by chi-square.
  - With many hydros and stages, k needs the Bonferroni correction, or the warning is aggregated per hydro: with 150 hydros, 60 stages and k = 3, about 24 false warnings would come out in a case with no divergence.
  - It is a warning, and not an error, because a conditioned external file, such as a forecast, may diverge from the climatology on purpose.
- **The version in which it appeared** was cobre/v0.4.0, when training started to accept `external` per class. The following changes restricted the defect to the graphs without external columns and to a PAR of order greater than zero. It predates the fork, and it is in v0.20.0.

### 7.2 With all phases `external`, the model is dispensable where it has no effect

- **Load and NCS.** The center and the standard deviation of the model change nothing under `external`: in a built case, the result came out bit for bit. Today the bus without statistics already enters the vector under `external` (`novomodelo-core/src/system/mod.rs:441-461`).
- **Order-zero inflow.** The engine swaps the model for the moments of the sample and builds the hydro even without `inflow_seasonal_stats`.
  - In the April 2026 DECOMP, the statistics of mean 0 and standard deviation 1 were replaced by mean 50 and standard deviation 2, in the 1,014 rows.
  - The bounds, the gap and the 204 cut and basis files were equal bit for bit in 3 iterations.
- **Inflow of order greater than zero.** The model remains required (§7.1).

### 7.3 The comparison of the two forms uses 1 opening

- **The sum of the cuts is sequential**, opening by opening, with weight 1/N in the expectation (`novomodelo-sddp/src/convergence/risk_measure.rs:379-391`).
- **The effect of N.** With N identical openings:
  - N = 2 and N = 4 come out bit for bit equal to N = 1;
  - N = 8 differs in rounding;
  - N = 3 and N = 10 follow another trajectory.
- **Under CVaR**, the weights are not powers of 2, and not even N = 2 is guaranteed.
- **That is why the equivalence test uses 1 opening.** N = 2 or N = 4 holds only for the expectation.
- **An external file of one scenario** serves as a reduced form only if the full form also uses 1 opening, because `external` limits the tree to the number of scenarios of the external file.
- **An engine option is recorded**, outside the work items: with an empty noise vector, use 1 opening. It is exact and saves solves, but it changes the bits of today's deterministic cases with N outside {1, 2, 4}.

### 7.4 The NCS outside the vector needs the availability in the template

- **Today the NCS template only reads the resolved capacity** (`novomodelo-sddp/src/lp/builder/columns.rs:911-944`). An NCS that leaves the vector would fall back on the capacity as a ceiling, without the fraction.
- **The load already does it right:** the template uses the mean × the factor even outside the vector (`novomodelo-sddp/src/lp/builder/rows.rs:332-348`).
- **What goes in.** [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622) puts `(C × a) × f` in the template. The two products go in that order, as in the stochastic part (`novomodelo-sddp/src/stochastic/noise.rs:316-321`), and the clipping comes after.

### 7.5 Under `external`, the NCS without statistics loses the profile

- **The defect.** In an `external` case in which no NCS has `non_controllable_stats`, every block gets factor 1 (`novomodelo-sddp/src/setup/stochastic_pipeline.rs:140-146`).
- **The evidence.** In a built case, the ratio between the bounds of blocks 0 and 1 became 1.0 in the three NCS, when it should be 1.41, 1.09 and 1.32. The load does not suffer from it.
- **The version in which it appeared** was cobre/v0.15.0, before the fork.
- **The fix** comes with the profile as entity data, in [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622). Until then, [#1624](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1624) warns.

### 7.6 The DECOMP starts to write a series instead of an external file

- **The DECOMP external file for load and NCS is not deck data.** The decks have no load or NCS uncertainty, and the external file that the converter writes is the mean of the statistics copied into every scenario (`decomp/pipeline.py:1340-1371`). That was 21,706 of 21,706 rows in the April, September and March decks.
- **In the common form, the DECOMP load and NCS become a series and leave the external file.**
  - In the April 2026 DECOMP, without the load external file, the bounds, the gap and the 204 cut and basis files came out equal bit for bit in 3 iterations.
  - The NCS external file can only leave together with [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622). Today the engine refuses the case without it ("the ncs class draws 52 entities under in-sample selection"): every NCS with statistics enters the vector, and the graph with external columns refuses a non-empty generated class (`novomodelo-sddp/src/setup/mod.rs:2586-2623`).
- **The profile goes to Parquet rounded to 15 digits**, as the bridge writes it today in the JSON (`novomodelo/case_writer.py:16-27`), so that the migration comes out neutral. Gaining the precision of the deck is a separate step, checked by tolerance.

## 8. Who delivers what

| Work item           | What it delivers                                                                                                                                                                                                                                                                                                                                 | How it is proven                                                                                                                                                                                                                                                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [#1619](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1619)        | This document, in `docs/design/`, and the load as an entity: the series, the profile, the model and the external file per load; the noise, the correlation and the openings per load; the effective center; the export of the load and the output per load. In the bridge: one load per deck record, the DECOMP load as a series and the dashboard reading the load from the bus output | Bit for bit on the migrated examples: there are 69 `load_seasonal_stats.parquet` in the repository, and none has a standard deviation greater than zero. Bit for bit in swapping the DECOMP load external file for the series. By tolerance on the converted cases with ANDE and the `c_adic.dat` items separated: in NEWAVE, 312 of 432 points identical, with a maximum difference of 1.5e-11 MW |
| [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622)         | The NCS in the common form: the series and the model as a fraction, the capacity in `ncs_bounds`, the per-block clipping, the availability in the template, the profile for every NCS and the new vector rule. In the bridge: the NEWAVE substitute capacity, the DECOMP NCS as a series, the end of the factor floors and the dashboard without `non_controllable_stats`             | Bit for bit on the `d15` and `d18` examples. By tolerance on the converted cases: in NEWAVE, 3,160 of 3,456 values equal, with a maximum difference of 3.6e-12 MW; in DECOMP, the clipping acts through rounding, on up to 30 points and up to 6.9e-11 MW; the floors change up to 0.00205 MW                                                                                |
| [#1624](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1624)  | Warnings and refusals for the scenario data that today passes without a warning. It does not change the LP                                                                                                                                                                                                                                       | `validate` on cases built for each rule, and the bit-for-bit result on the examples and on the converted cases                                                                                                                                                                                                                                   |
| [#1623](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1623)  | The export of the order-zero inflow under `external` with the moments that the engine used                                                                                                                                                                                                                                                       | Round trip: export, build an `in_sample` study with the exported file and check that the inflows of the backward openings come out equal bit for bit                                                                                                                                                                                             |
| Future inflow work item | The series of the deterministic hydro and the vector rule by standard deviation greater than zero                                                                                                                                                                                                                                            | The order-zero model with zero standard deviation against the series, with 1 opening. With a PAR of order greater than zero and zero standard deviation, the inflow is a recursion on the lags, and that test does not cover it                                                                                                                  |

**Delivery constraints:**

- **The bridge dashboard starts to read the load from the bus output in the same delivery** in which the load statistics become a series. Without them, it shows zero load and no bus, with no error.
- **The DECOMP NCS external file only leaves together with [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622).**
- **Relation to two work items that already exist:**
  - [#1590](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1590) ("Accept zero availability factor in the non-controllable plants") is resolved in the new profile files, which already accept a factor ≥ 0;
  - the check of the range of the NCS fraction follows what [#1592](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1592) decides.

## 9. The argument against and the recorded way out

**The argument.**

- **The roadmap, read to the letter.** It gives the load model and the NCS model the destination "first-class data **plus** a stochastic model", and describes as debt the demand that exists only as a mean and standard deviation per bus of the load model. In B, the stochastic load keeps the demand inside the model.
- **The practice.** The demand is a projection that comes from planning, and the standard deviation is its error. In B, when a load gains a standard deviation, the projection moves from `system/` to `scenarios/`. In design A, it was enough to add the standard deviation per stage.

**Why the decision did not change.**

- The models of the three classes go to the same uncertainty layer in the roadmap.
- What pulls the debt is the deterministic case: stage 2 of the roadmap depends on the demand as first-class data, and B serves that case.
- The roadmap describes a state with no load entity. After [#1619](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1619), there is an entity and there is a series.
- The projection fits in the center of the model without losing anything. Changing file is the cost of declaring the uncertainty.
- No bridge deck carries a stochastic load or NCS, so the form in which A and B diverge has no producer today.
- The roadmap is Cobre's, and novomodelo may diverge from it.

**The recorded way out.** If a stochastic case appears whose projection has to stay outside `scenarios/`, B later accepts the form "series + model with only the standard deviation", exclusive per entity.

- It applies only to the load and the NCS, which have no state. For the inflow, a mean that changes over time enters as a PAR variant, fitted in it.
- The `mean_` column of the model starts to accept null when the entity has a series.
- The rule of one declaration per entity loosens only for that pair. The series with the external file remains an error.
- The files of B remain valid, because a column that starts to accept null and an error that loosens are compatible changes.

**The cost of being wrong:**

| Design  | What gets fixed                                                         | If it is wrong                                                                            | Cost         |
| ------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ------------ |
| **B**   | The center of the stochastic entity inside the model                    | Accept the recorded way out. The files remain valid                                       | Low          |
| A       | The standard deviation file without a mean and the series under `external` | Put the center in the standard deviation file, rename the file and rewrite the converter and the dashboard | Medium to high |
| C       | The center of the PAR in the series                                     | Undo the semantics of the inflow and readjust the cases                                   | The highest  |
| D       | The deterministic entity of a stochastic case in the model with zero standard deviation | Migrate the converted cases again to the series when stage 2 arrives      | High         |

## 10. What is hard to change later

**Hard to change, because it fixes files or draws:**

- the role of each file (§3) and the export in the same scheme as the input;
- the series exclusive with the model and with the external file, as an error;
- the model with zero standard deviation accepted;
- the defaults: load and inflow with no default center, NCS with a = 1;
- who enters the noise vector, which fixes the order of the vector and the draws;
- the profile as entity data, in `system/`;
- the NCS as a fraction, with the capacity in `ncs_bounds`.

**Can change later without breaking the format:**

- the shape of the NCS clipping;
- the profile of the generated tree under `external`;
- the `block_id` in the series, which can be added;
- the noise per block, as a future variant of the model;
- the severity and the tolerances of each warning, including the k of §7.1;
- the engine option of 1 opening with the empty vector (§7.3);
- dispensing with the model that has no effect under `external` (§7.2);
- the in-memory types;
- what the bridge writes: per block or not, the substitute capacity and the precision of the profile.

**Decided on 2026-11-06, about the load entity:**

- **The name is `Load`, and the file `system/loads.json`.** It is the name the engine already uses everywhere: the seed of the out-of-sample draws is derived from the name of the class, `"load"` (`novomodelo-stochastic/src/noise/seed.rs`), and the same name is in `scenario_source.load`, in the correlation, in the `load_*` files and in the `load_mw` of the output. "Demand" is kept for the quantity.
- **The load has no type.** No novomodelo entity has a purely descriptive type, and no consumer would read it: the generic constraints and the comparator cite the load by id. The origin in the deck stays in the `name` and in the bridge. An optional field can come in later, when someone needs it, without breaking any file.
- **The load has no operation window.** It exists as long as the bus exists, like the bus itself, and out of operation it is a zero series. The fields `entry_stage_id`, `exit_stage_id` and `operational_start_date` can come in later, optional, without breaking any file.

**Decided on 2026-11-06, about the NCS output:** the column that identifies the NCS in the simulation output changes from `non_controllable_id` to `ncs_id`, the same name the input already uses in all files.

- The change goes in [#1622](https://dev.azure.com/ONSModelos/Modelos/_workitems/edit/1622).
- It breaks whoever reads the output: the output dictionary and the Python of novomodelo, the documentation that novomodelo-mcp ships, and the dashboard, the readers and the tests of the bridge. The CHANGELOG records it as incompatible.

## 11. What was not verified

- **The series and the per-load key were not run**, because they do not exist in today's binary. The bit-for-bit result of the migration comes from three sources:
  - cases with the same center in statistics with zero standard deviation, in a one-scenario external file and in `ncs_bounds`, which gave identical output;
  - the swap of the DECOMP load external file;
  - the template doing the same computation (`novomodelo-sddp/src/lp/builder/rows.rs:346`).
- **Several loads per bus were not tested.** Today's format has no such shape.
- **The inflow with a PAR of order greater than zero under `external`, in a graph with external columns,** was not run. By the code, there the backward pass reads the declared column, and the center of the PAR cancels out (`novomodelo-sddp/src/training/backward/replicated.rs:101-140`).
- **The per-stage coverage of the external file for the inflow and the NCS:** the path in the code is the same as for the load, but only the load was tested on the binary.
- **The effect of the clippings in the engine:** it was measured on the deck, with zero standard deviation, but did not run on the binary.
- **Whether NEWAVE renormalizes the block factors.**
- **Whether novomodelo-mcp reads the load statistics by file name:** there is no occurrence in `src/`, but the MCP tests were not read.

## 12. Deviations recorded by the load implementation

The rest of this document is the proposal as decided; this section records where the load implementation in v0.24.0 differs from it or clarifies it.

1. **Noise vector under `external`.** Under `external`, a load with a row in `scenarios/load_seasonal_stats.parquet` stays in the noise vector even with zero standard deviation (`model ∪ external`), as before. This deviates from the rule of §4.5, which admits under `external` only the load present in the external file. Setup still requires, under `external`, that every load with a row in the model be in `scenarios/external_load_scenarios.parquet` (the external-library check, not a `novomodelo validate` rule).
2. **No `block_id` in the external load file.** `scenarios/external_load_scenarios.parquet` has the columns `stage_id`, `scenario_id`, `load_id` and `value_mw`; the optional `block_id` column of §3 and §5 is left for later, and a file that has it is refused.
3. **Zero floor per load.** The zero floor of §5 applies per load to the stochastic loads, before the bus sum; the deterministic loads need no floor because `novomodelo validate` refuses (`semantic.5b.57`) a negative value in `value_mw` of `system/load_series.parquet`, in `mean_mw` of `scenarios/load_seasonal_stats.parquet` and in the `factor` of `system/load_block_factors.parquet`, so `simulation/loads/`, `load_value` and `bus_load_mean_mw` never show a negative value per load.
