# PCV-PatchCore: missing research definition

**Status: NOT DEFINED.** No architecture is implemented or proposed in code.
`src/models/pcv_patchcore.py` contains only an abstract interface
(`ProcessConditionedDetector.fit/predict`) and a class that raises `NotImplementedError`.

Information needed from the project lead before implementation:

1. **Process condition variable.** What is it (e.g. lighting condition, exposure,
   machine setting)? Is it known as metadata at test time, or must it be inferred?
2. **Conditioning mechanism.** E.g. per-condition memory banks, condition-aware feature
   normalisation, condition-dependent thresholds or score normalisation.
3. **Seen vs. unseen conditions.** Which conditions are available during training? MVTec AD 2
   trains on `regular` only, so the "conditioned" training data would have to be synthetic
   or come from another source. This must be stated explicitly.
4. **Comparison protocol.** PCV-PatchCore vs. PatchCore, vs. PatchCore + QARS, or both;
   same backbone/coreset ratio/input size for fairness.
5. **Source.** Is PCV-PatchCore taken from a publication (cite it) or our own proposal
   (then it is a hypothesis to be tested)?
