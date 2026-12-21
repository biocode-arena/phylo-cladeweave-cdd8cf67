# Cladeweave

Version 1.0.0. CPU maximum-likelihood phylogeny for aligned DNA or protein, with a posterior
split consensus. C++17, no third-party libraries.

## Algorithm

1. **Input.** FASTA labels are the first whitespace-delimited token. DNA or protein is detected
   from the letters. Identical sequences are collapsed and restored as zero-length ladders. Columns
   are compressed to weighted patterns (per locus when `loci.tsv` is usable). Gaps, `N`, `X` and
   ambiguity codes are handled as partially or fully unknown states.
2. **Starting tree.** Two BIONJ trees: one from closed-form gamma distances (K80 for DNA,
   Poisson for protein), one from pairwise maximum-likelihood distances under the model fitted on
   the first tree. The one with the higher likelihood is kept.
3. **Model.** Reversible 4- or 20-state model with four discrete gamma categories. Exchangeabilities
   are estimated from the input alignment: expected joint state counts for each branch are binned
   by evolutionary time and maximised with L-BFGS under a weak log-normal prior. The DNA prior has
   transitions at twice transversions. The protein prior is computed at run time from the standard
   genetic code (single-nucleotide codon neighbours) and a hand-written list of textbook side-chain
   classes. **No published or externally fitted matrix, profile set or weight is included.**
4. **Loci.** With usable loci (at least 48 patterns per locus on average) each locus gets its own
   rate and gamma shape. DNA sets of up to 400 loci also get per-locus exchangeabilities, shrunk
   towards the global estimate, and own frequencies only where they clearly raise that locus'
   likelihood.
5. **Protein site classes.** Expected state arrivals per site are clustered by EM into at most 19
   composition classes. Each class has its own frequencies, rate and shape, and exchangeabilities
   are refitted jointly. The classes are used only if the full mixture likelihood improves the BIC.
   The EM seeds are hand-written residue groups, not fitted profiles.
6. **Search.** Lazy subtree-prune-regraft (SPR). Each pruned subtree is scored on every branch
   within a radius, and the best targets get three-branch optimisation. Prunings are evaluated in
   parallel against a frozen tree and non-overlapping improvements are applied together. A batch
   that lowers the likelihood is rolled back and reduced. The coarse pass uses one posterior-mean
   rate per site; the final pass uses all gamma categories when the estimated work is small enough.
   Long alignments are screened on a rate-stratified pattern subset before full evaluation.
7. **Posterior consensus.** Eight fixed-seed chains start at the ML tree. Each visit to an inner
   branch makes a Gibbs choice among its three resolutions, and all three probabilities are added to
   the split weights. Splits are then accepted greedily by weight, giving a binary tree. Skipped when
   the work estimate allows fewer than 15 sweeps or memory would be excessive.
8. **Discordance refinement (more than two loci).** For each inner branch every locus gets marginal
   likelihoods of the three resolutions. A score that lets each locus follow another resolution with
   some probability bounds the influence of single loci. A branch changes only if the loci clearly
   disagree and this score prefers another resolution.

Likelihood kernels use 8-lane single-precision vectors with power-of-two rescaling, compiled for
AVX2/FMA and for baseline x86-64, and selected at run time.

## Workflow

`run.sh <msa.fasta> <out.nwk> <threads>` runs `bin/phylo`, building it first through `build.sh` if
absent. Inputs are `msa.fasta` and, if present beside it, `loci.tsv`. The output is one Newick tree.

| Stage | Source |
|---|---|
| FASTA, loci, encoding, duplicates, patterns | `src/align.cpp`, `src/align.h` |
| Distances and BIONJ | `src/start.cpp`, `src/start.h` |
| Substitution model, gamma rates, exchangeability fit | `src/model.cpp`, `src/model.h` |
| Likelihood vectors, branch optimisation, SPR scan, expected counts | `src/engine.cpp`, `src/engine.h` |
| SIMD kernels | `src/kernels.inc`, `src/kernels.h`, `src/kernels_avx2.cpp`, `src/kernels_generic.cpp` |
| Model rounds and SPR rounds | `src/search.cpp`, `src/search.h` |
| Topology sampling and consensus | `src/sampler.cpp`, `src/sampler.h` |
| Strategy, site classes, locus refinement, work and memory budgets | `src/pipeline.cpp`, `src/pipeline.h` |
| Tree structure and Newick output | `src/tree.cpp`, `src/tree.h` |
| Threads, aligned memory, random numbers | `src/util.h` |
| Entry point | `src/main.cpp` |

`PHYLO_VERBOSE=1` prints progress and `PHYLO_SEQTYPE=dna|protein` overrides type detection. Other
tuning variables in the source act only when compiled with `-DDIAG`, which `build.sh` does not do.

## References

Methods were implemented from general knowledge of this literature; no code was copied, and the
papers were not consulted during development.

- Felsenstein 1981, J Mol Evol: pruning algorithm.
- Tavare 1986: general time-reversible model. Kimura 1980, J Mol Evol: K80 distance.
- Yang 1994, J Mol Evol: discrete gamma rates.
- Saitou and Nei 1987; Gascuel 1997, Mol Biol Evol: neighbour joining and BIONJ.
- Stamatakis 2006: per-site rate approximation; Stamatakis et al. 2005: lazy SPR (RAxML).
- Holmes and Rubin 2002, J Mol Biol: expectation maximisation for substitution matrices.
- Lartillot and Philippe 2004, Mol Biol Evol: site-heterogeneous profiles. Wang et al. 2018, Syst
  Biol: site-specific profiles from a guide tree.
- Mirarab et al. 2014, Bioinformatics: quartet-based species trees under lineage sorting.
- Liu and Nocedal 1989: L-BFGS.

## Development results

The only supplied data were `dev/mini`: one DNA alignment, 60 taxa, 800 sites, 57 true inner splits.
Machine: AMD EPYC 7543, 8 threads. No data were simulated or downloaded.

### Full development alignment

Command: `./run.sh ../dev/mini/msa.fasta out.nwk 8`, scored with `score_tree` from the supplied
scorer.

| Measure | Value |
|---|---|
| Split recall, submitted settings | 0.9298 (53 of 57), normalised RF 0.0702 |
| Same, sampler seed varied (6 seeds) | 0.912 to 0.930, mean 0.921 |
| ML tree without the consensus step | 0.8772 in the final version (0.8947 in earlier versions) |
| Wall time, 1 / 2 / 4 / 8 threads | 1.12 / 0.59 / 0.35 / 0.23 s (3 runs each) |
| Peak memory, 1 / 8 threads | 22 MB / 48 MB |

The submitted seed is at the favourable end of the seed range, so about 0.92 is the fairer figure.
Outputs were byte-identical for 1, 2, 4 and 8 threads. A search started from the true topology moved
to a tree of higher likelihood, so the missed splits reflect limited signal, not a failed search.

### Subsets of the development alignment

48 subsets: 16 with 400 random sites, 16 with 40 random taxa, 16 with 600 random sites; one thread
each. They come from one alignment and are therefore strongly correlated.

| Variant | Mean recall | CPU s per run |
|---|---|---|
| Submitted | 0.8559 | 0.80 |
| Without consensus | 0.8517 | 0.39 |

The paired difference is 0.0042 with standard error 0.0037 (18 better, 13 worse, 17 equal): **not
statistically significant**. The consensus is kept for its expected benefit and small cost.

Other measurements on these subsets:

- Number of site-rate bins in the sampler (an earlier version): 4 gave 0.843, 6 gave 0.858, 10 gave
  0.849. This spread looks like noise; 6 was kept, so figures using it are slightly optimistic.
- BIONJ alone: 0.677 with closed-form distances, 0.725 with model-based distances.
- Twenty random restarts per subset raised the log-likelihood by 0.05 on average (maximum 0.74) and
  did not improve recall. The feature was removed.

### Functional checks

- 18 edge cases cut from the supplied alignment, each in DNA and forced-protein mode: 1 to 8 taxa, 1
  to 50 sites, duplicates, special characters in labels, heavy gaps, an all-gap sequence, ambiguity
  codes. All gave valid trees with the right labels.
- Branches meant for large inputs were run on the development alignment by lowering their thresholds
  in a diagnostic build. All completed with valid trees.
- The protein code was run on the DNA alignment read as amino-acid letters: recall 0.9298 in 2.5 s
  with 8 threads. This tests the code, not protein accuracy. Site classes were rejected by the BIC
  there; when forced on, recall fell to between 0.81 and 0.89 in different configurations.
- Artificial locus tables (4 and 8 equal blocks) triggered no discordance rearrangements.

### Not measured

- Accuracy and run time on real protein alignments: none were supplied.
- Benefit of the site classes: they need real protein data.
- Discordance refinement on loci that truly disagree: no such data were supplied, so only its
  inactivity on concordant data was checked.
- Run time and memory for many taxa or long alignments: the largest supplied input has 60 taxa and
  800 sites, and creating larger ones was not permitted.
- Comparison with other phylogeny programs: not run here; the harness performs it.

## Limits

- All accuracy evidence comes from one small DNA alignment. Other settings may behave differently.
- The model is stationary and reversible. Composition shifts between lineages and lineage-specific
  rate changes are not modelled.
- Protein exchangeabilities come from the input alone, so short protein alignments lean on the
  genetic-code prior and may do worse than tools with empirically fitted matrices.
- Site classes are assigned on a guide tree, which can favour that tree.
- Discordance refinement is a local rearrangement of the concatenation tree, not a full coalescent
  method.
- Distances need memory quadratic in the number of taxa (8 bytes per pair, 4 above 16000 taxa, plus
  temporary copies). Very large inputs may use an even subset of patterns to bound memory.
- Trees are fully resolved even where support is weak. Branch lengths are approximate and there are
  no support values.
- x86-64 only. Without AVX2 and FMA a fallback is used that needed about six times the CPU time on
  the development alignment (6.7 s against 1.2 s) and gave the same recall.
- Results are deterministic for a given machine type. The AVX2 and baseline kernels round
  differently and can resolve near-ties differently.
