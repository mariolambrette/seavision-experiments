# v3 post-hoc analyses (schedule WP28)

What is analysed after WP27 has scored the eight search winners once on OzFish
test, and by which rule. **The rules come first:** this folder's `spec.yaml` is
committed before WP27 reads the test set, so that no rule here can be bent to a
test score, whether or not the analysis scores anything new. Nothing here
chooses anything: the winners, the three backbones for retraining and every
setting stay as they are. Decisions and their evidence, with full references:
project doc *WP28 config decisions* (18–27 December 2026), cited here as point 1
and so on.

| File | What it is |
|---|---|
| `spec.yaml` | **What** is analysed and how. Committed before WP27 reads the test set; never edited once it has: a change is a new version (`v3.1`) in its own output folder. |
| `run.yaml` | Where from and where to. The only file here with machine paths; it never changes what is produced. |
| `README.md` | This file. |

The code is written after this config, in stages (below), and records this
spec's sha256. **What is here** (point 8): everything that reads OzFish test,
items 1 to 4, 6 (stereo pairs) and 7 of the schedule's WP28. Item 5 (FishWIO,
FathomNet, YOLO-BRUV) and the FishWIO tracks get a spec of their own, committed
before any of their crops is scored, with the eight winners exactly as they are.

## Fields of `spec.yaml`

### Inputs and general rules

| Field | Value | Why |
|---|---|---|
| `spec_format`, `version`, `decided`, `amended` | 1, v3, 2026-12-27, 2026-12-30 | Layout of this file; the output version; the date the last point was settled; the date of the one amendment (the tree-route test, below), made after WP27's choice of three and before any test score. |
| `inputs.winners_spec`, `search_spec` | repo paths | Which tests exist and how a configuration is scored. Named, not pinned: WP27's manifests record the winners spec's sha256, and the search spec pins every input of the scoring. |
| `inputs.coco_main_sha256` | the collation's sha256 | The crop sizes (point 3) are read from it, and from nothing else the search pins. The value the split and tree specs pin. |
| `inputs.stereo_pairs` | WP30's pair file | Point 6. Not written yet; its manifest's sha256 is recorded with the results. |
| `general.backbones`, `results` | all eight; the image-only winner (`text_off`) | Each backbone's winner, as the schedule says. Text on and names only are reported by WP27 and not analysed here (Claude's default, 27 December). |
| `general.test_job` | `main-test` | The winners spec's main test, the same score as validation on other deployments; an analysis that reads another of WP27's tests says so. |
| `general.needs` | every WP27 manifest passed, its files checked against their hashes | WP28 reads WP27's per-crop files; they must be the ones WP27 checked. |
| `general.chooses`, `adopted` | nothing; never | A swap or configuration that beats a winner on test is reported as that. Using it would be a choice made on test, so the chosen model's test score would no longer be clean (point 1; Cawley and Talbot, 2010). |
| `general.new_scoring.code` | the search's own | Points 1, 2 and 7b score configurations or crops WP27 did not. They go through `score_trial` and WP27's job classes, unchanged, so they are scored as the winners were. |
| `general.new_scoring.first` | the winner rescored on test equal to WP27's file; configurations with a validation record rescored there and equal | Shows the code, libraries and machine still give what WP26 and WP27 gave, before anything new is read (as WP27 point 5). |
| `general.new_scoring.scored`, `printed` | once, never overwritten; nothing printed before every check passes | As WP27 point 5: the harm in reading a test set again is letting what it said shape the next analysis (Dwork *et al.*, 2015). A crashed run is finished by the same command; a correction is a new version. |
| `general.timing` | fit and classify per k, label propagation's graph, the processing, apart; reading excluded; the GPU and versions | Point 1, Mario 18 December: time is recorded wherever test is scored. `score_trial` already times fitting and classifying per k after reading and processing; the graph and the processing are added. LDA runs on the CPU, the rest on the GPU, so the times compare the code as it runs, not the methods. |
| `general.checks` | written with the code | Each check shown to fail on input broken for it, as for every package. |

### Uncertainty

| Field | Value | Why |
|---|---|---|
| `uncertainty.bars` | 2 SE | One rule for the whole paper, fixed before any score was seen: the tie rule agreed with Sareh (26 November). With 10 draws it is a 92% interval (p = 0.077), not 95% (point 1). |
| `paired_same_crops` | SE of the 10 per-draw differences | Two results on the same crops (a swap and its winner; both views and one view; two winners' risk–coverage areas): the tie rule's paired comparison. The draws share crops, so the SE is optimistic (Dietterich, 1998; Nadeau and Bengio, 2003); said in the methods. |
| `between_species` | SE across the species of each set | A gap between two sets of species (held-out and the rest; unknown species by group). Every draw keeps the same species and crops, so the spread over draws cannot show how far other species would differ; the unit that differs between the sets is the species (point 4). Species of one genus are not independent, so even this is a little narrow; the genera are given with it. |
| `between_backbones` | SE across the eight | Point 2's shortfall averaged over the eight winners. |
| `model` | the model's 95% Wald intervals | Point 3: crops repeat across draws and cluster by species, survey and deployment; the mixed model's own intervals account for that, where an SE over draws covered the truth in about a fifth of simulated cases (point 3). |
| `rank_correlation` | Fisher's z, variance 1.06 / (n − 3) | Point 2: the interval for a Spearman correlation (Fieller, Hartley and Pearson, 1957). With 20 configurations a correlation of 0.9 is known to 0.75–0.96. |
| `p_values` | none | What is read is the size, and the pattern over the eight backbones. With hundreds of comparisons on draws that share crops, a 5% error rate could not be claimed. |

### 1. Ablations, and what accuracy costs

| Field | Value | Why |
|---|---|---|
| `ablations.settings`, `values` | readout, geometry, enhancement, mirror, centring, whitening, classifier, route; one at a time, every other value | Which choices matter near each winner. Changing one setting at a time around the best configuration, over all its values, is local parameter importance (Biedenkapp *et al.*, 2018); here the swaps themselves are scored. It says nothing about settings that act together (Saltelli and Annoni, 2010), and shows what is lost by changing one thing, not how good the alternative could be if everything were tuned for it. |
| `ablations.test`, `backbones` | `main-test`; all eight | On test, because the winner was picked on validation, where every swap would look worse partly by selection (Cawley and Talbot, 2010). All eight, so that a pattern can be told from one backbone's quirk. The claim is about frozen backbones on reef BRUV crops, not fish classification in general (van Rijn and Hutter, 2018, needed 100 datasets for that). |
| `ablations.readouts` | every stored readout | Not only step 2's three, so the readout's effect is measured over the whole range. |
| `ablations.rule` | every other classifier setting on the winner's route | All shown, never only the best, since picking it would be choosing on test. Prototype on the tree route at each searched temperature; label propagation always direct. |
| `ablations.route` | the other route; none for label propagation; a direct prototype winner at T = 0.07 | Label propagation's tree route is its direct route (WP25 9c). A direct prototype winner needs a temperature on the tree, which is the reporting one (WP25 decision 10). |
| `ablations.tree_route_test` | per backbone: the best tree-route configuration on validation (equal means: earliest trial) and its twin on the direct route, only the route changed; both scored once on `main-test`; the tree minus the twin per draw (2 SE), for species, genus, family and order recall; the same measures against the winner's; a backbone with no tree-route configuration reported | Added 30 December, after the choice and before any test score (Mario): every winner is label propagation, whose tree route is its direct route (WP25 9c), so the route swap is empty and no tree-route setup would be scored on test. This keeps the named test of the tree route's purpose (a more accurate genus; WP25 9d). Both are picked on validation, so the test stays clean. The tree configuration's other settings were tuned for the tree and its twin's were not, so the comparison leans slightly to the tree. Against the winner: whether SeaVision would get a better genus from its best tree setup, which also classifies one crop at a time where label propagation needs the whole survey's crops. |
| `ablations.text_swaps` | none | WP27 scores text on, text off and names only. |
| `ablations.compared`, `reported` | the swap's area minus the winner's per draw, mean, SD and 2 SE, recall per k too; per setting, and in how many backbones clearly worse or better | "Clearly": the mean at least 2 SE from zero, in either direction. About 260 comparisons on draws that share crops, so a few clear differences will be chance; the pattern over the eight is what is read (point 1). |
| `ablations.route_swap_also` | genus, family and order recall | The route swap is the named test of the tree route's purpose: does it reach a more accurate genus? Read as the taxon with the most probability in total on both routes, averaged over the species (WP25 9d). |
| `ablations.cost.images_per_crop`, `pick` | 1, 2, 4, 8; the highest validation score the search scored at each count | What a cheaper model gives up, at every cost, as a curve rather than one rule's answer. Each point chosen on validation, so its test score is as clean as the winner's. Each point is the best the search found at that cost, not the best there is; the number scored at each count is reported (point 1). |
| `ablations.cost.measure`, `gflops_per_image` | images per crop × operations per image | Operations, because time depends on the hardware (Schwartz *et al.*, 2020); no single measure ranks models fairly (Dehghani *et al.*, 2022), so images per crop and the GPU are given with it. Counted with PyTorch's attention fast path off and the plain kernel: with it on, 35–36% of the CLIP-type models' work goes uncounted with no warning (point 1). |
| `ablations.cost.embedding_time` | later | A cost run on training crops, needing no test crop and no rule, before a backbone is picked for speed (Mario, 18 December). |

### 2. Ranking check

| Field | Value | Why |
|---|---|---|
| `ranking_check.configurations`, `per_backbone` | the first 20 of each search's random phase (asks 0–99 in order, repeats passed over, the winner left out); 160 in all | Separates validation flattering the winner from test being easier or harder. The random ones were drawn before any score could guide the search, so validation did not pick them; taking them in order leaves nothing to choose. With 20, the winner's gap is measured to 1.17 times its own scatter (point 2). Step 2 chose the readouts they draw from, so they are very slightly flattered and the winner's gap, if anything, understated. |
| `ranking_check.computed` | Spearman correlation; a least-squares line of test on validation per backbone; the winner's shortfall below it, averaged over the eight | Whether validation puts setups in the right order, and how far it flattered the winner. A line, not the average drop, because strong and weak setups need not drop alike (Recht *et al.*, 2019, found slopes of 1.7 and 1.1). |
| `ranking_check.figure` | test against validation, the line of equal scores | As Recht *et al.* (2019) and Roelofs *et al.* (2019). |

### 3. Crop size

| Field | Value | Why |
|---|---|---|
| `crop_size.reads` | WP27's per-crop files; each crop's size from the collation | Nothing scored. |
| `crop_size.outcome`, `ks` | per crop and k, right in m of the n draws in which it is a query; each k fitted on its own, all four reported | A crop is right or wrong, so a binomial model turns those results into a continuous curve without size groups. None picked after seeing results. |
| `crop_size.size` | log2 of the crop's short side in pixels, before any resizing | OzFish crops are their annotated boxes (WP3: crop geometry exact), so the collation's image width and height are the box. On log2, a slope is per doubling. |
| `crop_size.split`, `survey` | within (difference from the species' mean in its survey) and between (that mean); survey from the split | Size and species are confounded: small species are both small and possibly hard. The within effect compares crops of the same species in the same survey, so species cannot explain it: it is the answer (van de Pol and Wright, 2009). |
| `crop_size.model` | binomial logit; random intercepts for species within survey, deployment and crop; unweighted; `glmmTMB` | A generalised linear mixed model (Bolker *et al.*, 2009). The crop term absorbs overdispersion (Harrison, 2015). The computer-vision precedent: NIST's face-recognition studies modelled the effect of face size on verification with a mixed model, people as random effects (Beveridge *et al.*, 2009; 2010). Checked on made-up data with a known answer before it was decided (point 3). |
| `crop_size.model.not_converged` | refitted once with BFGS, else reported as not converged | Fixed now, so no setting is tried after seeing the data. |
| `crop_size.shape`, `plain` | the same model with a squared within term; a logistic on size alone | Whether the effect levels off; and what pooling every crop would conclude, to show what the split changes. |
| `crop_size.headline`, `also` | the within odds ratio per doubling with its 95% interval; recall of a typical species at half, the same and twice its mean size; the between slope | Readable as an effect and as recall. |
| `crop_size.figure` | per backbone and k: the fitted curve with its band, the plain curve, observed recall in size groups (display only), crops by size | Which panels go in the main text is settled with the figures; all are reported. |
| *Limit* | apparent size | In real footage distance, haze and the fish's age go with size. Shrinking crops to test pixels alone is a separate experiment, done on training crops if ever wanted. |

### 4. Held-out genera

| Field | Value | Why |
|---|---|---|
| `heldout.headline` | the per-k test at k = 20: 12 held-out species against the other 135 | The frozen baseline WP29's retrained models are compared with. The test the split was drawn to give (WP22 decision 4). Frozen backbones train on nothing, so a gap here only says those species are harder; the result is the change after retraining (point 4). As the base-to-new comparison for vision-language models (Zhou *et al.*, 2022). |
| `heldout.also` | k = 1, k = 5, and the main score split 6 against 63 | *Macolor* is usable only to k = 5, so it appears only there; the main test's six come from three genera. |
| `heldout.measures` | recall, genus and family recall, each held-out species | The mean hides which genus drives it: half the headline's species are *Naso*. |
| `heldout.expected` | counts from the draws | The code stops if the draws disagree. |
| `heldout.second_test` | WP29 | Held-out fish in training deployments ("unseen genus, familiar place") mean nothing to a frozen backbone and need draws of their own; WP29 scores the frozen models on them before retraining. |

### 6. Stereo pairs

| Field | Value | Why |
|---|---|---|
| `stereo.pairs`, `pair_rule`, `ambiguous` | pairs whose two views are both queries; WP30's rule; frames with more than one fish of the species left out, never guessed | 89% of OzFish crops are one of two simultaneous views of a fish (36,012 pairs, WP3). The draws fill references by deployment, so both views are on the same side. Leaving ambiguous frames out changes which species supply pairs (schooling species fewer), so pairs kept and left out are counted per species. |
| `stereo.questions.fail_together` | the correlation of the two views' errors, per k | How much a second view of one fish is worth as evidence: the score's effective sample size is its crop count over 1 + 0.89ρ (Kish, 1965), which bears on every SE here. |
| `stereo.questions.both_views` | the two top-five lists added (the sum rule, equal weights), given to both crops, scored as the score on the paired crops, against each view alone on the same crops | A stereo deployment of SeaVision could pair the views and use both. The weighted sum rule, as the text blend (Kittler *et al.*, 1998). |
| `stereo.questions.both_views.exactness` | pairs whose answer full probabilities could change, counted | Adding top fives treats a species outside one as zero; this measures the approximation rather than assuming it small. |
| `stereo.embedding_distance` | WP29 | If it is to inform the training loss it must not be measured on test (Dwork *et al.*, 2015); on training crops, with different fish in the same frame pair as the control, before the loss is chosen (as time-contrastive networks contrast simultaneous views with nearby moments; Sermanet *et al.*, 2018). |

### 7. Declining to answer (pilot)

| Field | Value | Why |
|---|---|---|
| `declining.confidence`, `threshold` | the winner's own top probability; none | The plainest score, used for both questions by Hendrycks and Gimpel (2017). The probabilities of different rules are on different scales, so the measures below depend only on how each winner ranks its own crops. A threshold, with its guarantee across sites, is WP17's. |
| `declining.errors_on_known` | risk–coverage per crop, its area; equal confidence kept together | Does confidence pick out mistakes on species it has references for? Selective classification (Geifman and El-Yaniv, 2017). From WP27's files; nothing scored. |
| `declining.unknown_species.species`, `crops` | the 180 species of the per-k tests outside the 69; all their test crops | Does the winner notice a fish with no references? A published list (WP23's), each with at least 11 crops in at least two deployments; a species never usable at any k is left out (Claude, writing the config: replaces "at least 10 crops in test", 27 December). |
| `declining.unknown_species.references`, `measure` | `main-test`'s draws; AUROC of each unknown species' crops against the known crops, per draw and k, then the mean over draws | The scoring functions never read a query's true species, so these crops go through a winner unchanged; centring, whitening and label propagation already use every test crop. |
| `declining.unknown_species.groups` | same genus as one of the 69, same family, further | A close relative is the hard case: fine-grained open-set benchmarks split unknown classes by similarity for this reason (Vaze *et al.*, 2022). |
| `declining.left_to_wp17` | threshold, background crops, backing off to genus or family | OzFish has no background crops; backing off needs a threshold. Genus recall itself is reported by the route swap. |

### Stages

| Field | Value | Why |
|---|---|---|
| `stages` (`each_writes`, `refuses`, `order`, `figures`) | new scorings, then tables, then the size model in R; each writes its results and a manifest (commit, inputs' sha256, versions) and refuses without the previous stage's; figures in an R Markdown document outside the repository that only reads finished results | Mario, 26 December: every answer reproduced by one script that runs the stages in order. Notebooks are not the record, since they run out of order and keep hidden state (Pimentel *et al.*, 2019). |

## References

- Beveridge, J.R. *et al.* (2009) 'Factors that influence algorithm performance in the Face Recognition Grand Challenge', *Computer Vision and Image Understanding*, 113(6), pp. 750–762. https://doi.org/10.1016/j.cviu.2008.12.007
- Beveridge, J.R. *et al.* (2010) 'FRVT 2006: Quo vadis face quality', *Image and Vision Computing*, 28(5), pp. 732–743. https://doi.org/10.1016/j.imavis.2009.09.005
- Biedenkapp, A. *et al.* (2018) 'CAVE: configuration assessment, visualization and evaluation', *Learning and Intelligent Optimization (LION 12)*, pp. 115–130. https://doi.org/10.1007/978-3-030-05348-2_10
- Bolker, B.M. *et al.* (2009) 'Generalized linear mixed models: a practical guide for ecology and evolution', *Trends in Ecology & Evolution*, 24(3), pp. 127–135. https://doi.org/10.1016/j.tree.2008.10.008
- Cawley, G.C. and Talbot, N.L.C. (2010) 'On over-fitting in model selection and subsequent selection bias in performance evaluation', *Journal of Machine Learning Research*, 11, pp. 2079–2107.
- Dehghani, M. *et al.* (2022) 'The efficiency misnomer', *ICLR*. https://doi.org/10.48550/arXiv.2110.12894
- Dietterich, T.G. (1998) 'Approximate statistical tests for comparing supervised classification learning algorithms', *Neural Computation*, 10(7), pp. 1895–1923. https://doi.org/10.1162/089976698300017197
- Dwork, C. *et al.* (2015) 'The reusable holdout: preserving validity in adaptive data analysis', *Science*, 349(6248), pp. 636–638. https://doi.org/10.1126/science.aaa9375
- Fieller, E.C., Hartley, H.O. and Pearson, E.S. (1957) 'Tests for rank correlation coefficients. I', *Biometrika*, 44(3–4), pp. 470–481. https://doi.org/10.1093/biomet/44.3-4.470
- Geifman, Y. and El-Yaniv, R. (2017) 'Selective classification for deep neural networks', *NeurIPS*. https://doi.org/10.48550/arXiv.1705.08500
- Harrison, X.A. (2015) 'A comparison of observation-level random effect and Beta-Binomial models for modelling overdispersion in Binomial data in ecology & evolution', *PeerJ*, 3, e1114. https://doi.org/10.7717/peerj.1114
- Hendrycks, D. and Gimpel, K. (2017) 'A baseline for detecting misclassified and out-of-distribution examples in neural networks', *ICLR*. https://doi.org/10.48550/arXiv.1610.02136
- Kish, L. (1965) *Survey sampling*. New York: Wiley.
- Kittler, J. *et al.* (1998) 'On combining classifiers', *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 20(3), pp. 226–239. https://doi.org/10.1109/34.667881
- Nadeau, C. and Bengio, Y. (2003) 'Inference for the generalization error', *Machine Learning*, 52(3), pp. 239–281. https://doi.org/10.1023/A:1024068626366
- Pimentel, J.F. *et al.* (2019) 'A large-scale study about quality and reproducibility of Jupyter notebooks', *MSR 2019*, pp. 507–517. https://doi.org/10.1109/MSR.2019.00077
- Recht, B. *et al.* (2019) 'Do ImageNet classifiers generalize to ImageNet?', *ICML*, PMLR 97. https://doi.org/10.48550/arXiv.1902.10811
- Roelofs, R. *et al.* (2019) 'A meta-analysis of overfitting in machine learning', *NeurIPS*, 32.
- Saltelli, A. and Annoni, P. (2010) 'How to avoid a perfunctory sensitivity analysis', *Environmental Modelling & Software*, 25(12), pp. 1508–1517. https://doi.org/10.1016/j.envsoft.2010.04.012
- Schwartz, R. *et al.* (2020) 'Green AI', *Communications of the ACM*, 63(12), pp. 54–63. https://doi.org/10.1145/3381831
- Sermanet, P. *et al.* (2018) 'Time-contrastive networks: self-supervised learning from video', *ICRA*. https://doi.org/10.1109/ICRA.2018.8462891
- van de Pol, M. and Wright, J. (2009) 'A simple method for distinguishing within- versus between-subject effects using mixed models', *Animal Behaviour*, 77(3), pp. 753–758. https://doi.org/10.1016/j.anbehav.2008.11.006
- van Rijn, J.N. and Hutter, F. (2018) 'Hyperparameter importance across datasets', *KDD*, pp. 2367–2376. https://doi.org/10.1145/3219819.3220058
- Vaze, S. *et al.* (2022) 'Open-set recognition: a good closed-set classifier is all you need?', *ICLR*. https://doi.org/10.48550/arXiv.2110.06207
- Zhou, K. *et al.* (2022) 'Conditional prompt learning for vision-language models', *CVPR*. https://doi.org/10.1109/CVPR52688.2022.01631