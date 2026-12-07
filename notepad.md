# Jev-assisted concept labeling for CBM training data
Use Jev to label predefined concepts, with human review for uncertain cases. Compare against expert annotations and evaluate annotation cost, calibration, and downstream accuracy.

### decision models
- Jev API: https://docs.typesafe.ai/introduction
- OpenJev: https://huggingface.co/openjev/openjev

## If successful, label new dataset and train CBM vs DNN

# Questions

- what is an appropriate confidence threshold before human intervention required? should this be tuned/evaluated as an experimental group?
- how to determine satisfactory concept label accuracy, especially before generalizing to unlabeled annotation?
- for existing labeled datasets, how to ensure no JEV training contamination?
  - Text-only probe: ask the concept Noul/Choice with the image removed but class name/ID present. High accuracy with no pixels = recalling dataset structure. Report full-image vs text-only gap per model; worst case gap = 0.
- Just OpenJev, OpenJev then Typesafe, or both at start?
- Use one of or all 3 datasets? Use them in same way as part of experimental variety or use each for different experimental purpose (ie 3 groups/experiment or 3 experiments)?
- experimental groups across different Jev strategies??	
  - strat 1: loop boolean/noul over k concepts for n data points
  - strat 2: make k choices for each n
    - not sure if possible with OpenJev for k> options=52
  - from typesafe docs: 
    - indicate strat 1 possibly better?
		`Atomic questions, composed in code
		System One models work best when each question asks one specific, well-scoped thing. Think of each question as a gut-check determination: the kind of judgment a highly knowledgeable person could make in a few seconds given the right context.
		If the question you want to ask would require extended reasoning or weighs multiple independent factors, decompose it. Ask each factor as a separate question, then combine the results with logic in your code. This keeps each individual evaluation reliable and gives you full control over how dimensions are weighted.
		`


### labeled datasets
- Birds (CUB-200-2011)
  - k=112 concepts, n=11,778 observations
- Derm7pt
- CelebA


### unlabeled datasets
high stakes domains where DNNs are used exclusively.
- eg EU AI act allows for black boxs with no explanations


### references

- bird data set: `@techreport{WahCUB_200_2011,
	Title = ,
	Author = {Wah, C. and Branson, S. and Welinder, P. and Perona, P. and Belongie, S.},
	Year = {2011}
	Institution = {California Institute of Technology},
	Number = {CNS-TR-2011-001}
	}`

- derm7pt: `@article{Kawahara2019-7pt,
	author = {Kawahara, Jeremy and Daneshvar, Sara and Argenziano, Giuseppe and Hamarneh, Ghassan},
	doi = {10.1109/JBHI.2018.2824327},
	journal = {IEEE Journal of Biomedical and Health Informatics},
	number = {2},
	pages = {538--546},
	title = {Seven-point checklist and skin lesion classification using multitask multimodal neural nets},
	volume = {23},
	year = {2019}
	}`

