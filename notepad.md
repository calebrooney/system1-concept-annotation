# Jev-assisted concept labeling for CBM training data

Use Jev to label predefined concepts, with human review for uncertain cases. Compare against expert annotations and evaluate annotation cost, calibration, and downstream accuracy.

### decision model

- Jev API: https://docs.typesafe.ai/introduction

## If successful, label new dataset and train CBM vs DNN

# Questions

- what is an appropriate confidence threshold before human intervention required? should this be tuned/evaluated as an experimental group?
- how to determine satisfactory concept label accuracy, especially before generalizing to unlabeled annotation?
- for existing labeled datasets, how to ensure no JEV training contamination?
  - Text-only probe: ask the concept Noul/Choice with the image removed but class name/ID present. High accuracy with no pixels = recalling dataset structure. Report full-image vs text-only gap per model; worst case gap = 0.
- Use datasets each for different experimental purpose 
  - CUB: reproduce trained CBM and DNN from paper and compare against JEV-labeled CBM
- experimental groups across different Jev strategies??	
  - strat 1: loop boolean/noul over k concepts for n data points
  - strat 2: make k choices for each n
  - from typesafe docs: 
    - indicate strat 1 possibly better?
      `Atomic questions, composed in code   System One models work best when each question asks one specific, well-scoped thing. Think of each question as a gut-check determination: the kind of judgment a highly knowledgeable person could make in a few seconds given the right context.   If the question you want to ask would require extended reasoning or weighs multiple independent factors, decompose it. Ask each factor as a separate question, then combine the results with logic in your code. This keeps each individual evaluation reliable and gives you full control over how dimensions are weighted.`   

# metrics

- cost per experiment/labelling run ($ first, but tokens as well in case of pricing changes)
- training contamination: test vs control accuracy gap

### labeled datasets

- Birds (CUB-200-2011)
  - k=112 concepts, n=11,778 observations
- Derm7pt
- CelebA

### unlabeled datasets

high stakes domains where DNNs are used exclusively.

- eg EU AI act allows for black boxs with no explanations

## contamination
Preregistered hypotheses and pass/fail thresholds (250 paired images per dataset, hosted Jev API only):
- H1 (no ID memorization, `id_only`): Pass if balanced accuracy is within +3 pts of chance (`<= 53%` binary; `<= 33%` Derm7pt multi-class) and raw accuracy is within +2 pts of majority baseline. Flag contamination if `> +5 pts` above chance with 95% bootstrap CI above 0.
- H2 (visual reliance, `clean_image` vs `id_only`): Pass if balanced accuracy gap is `>= +15 pts` on CUB and CelebA, and `>= +10 pts` on Derm7pt.
- H3 (pixel grounding, `counterfactual_image` erased concepts): Pass if true-positive recall and predicted positive rate each drop by `>= 50%` relative to `clean_image`. Flag memorization or prior leakage if relative drop is `< 20%`. Skip concepts with `clean_image` recall `< 20%` as inconclusive.
- H4 (edit specificity, `counterfactual_image` control concepts): Pass if balanced accuracy drops by `<= 5 pts` from `clean_image`.
- H5 (labeling readiness, `clean_image` go/no-go gate): Pass with balanced accuracy `>= 70%`, macro-F1 `>= 65%`, and Brier Skill Score `>= 15%` on CUB and CelebA; on Derm7pt, binary balanced accuracy `>= 60%` (multi-class `>= 45%`), macro-F1 `>= 55%`, and Brier Skill Score `>= 15%`.

### references

- bird data set: `@techreport{WahCUB_200_2011,   Title = ,   Author = {Wah, C. and Branson, S. and Welinder, P. and Perona, P. and Belongie, S.},   Year = {2011}   Institution = {California Institute of Technology},   Number = {CNS-TR-2011-001}   }`
- derm7pt: `@article{Kawahara2019-7pt,   author = {Kawahara, Jeremy and Daneshvar, Sara and Argenziano, Giuseppe and Hamarneh, Ghassan},   doi = {10.1109/JBHI.2018.2824327},   journal = {IEEE Journal of Biomedical and Health Informatics},   number = {2},   pages = {538--546},   title = {Seven-point checklist and skin lesion classification using multitask multimodal neural nets},   volume = {23},   year = {2019}   }`

