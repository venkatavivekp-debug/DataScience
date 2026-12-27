# Academic sources and contributions

The University of Georgia coursework covered regression and neural networks. The repository separates results reported in the coursework from later experiments that can be run here.

## Regression

The original regression submission at revision `a7a783ecbc6cee275cf0f66b5312683bcd478a1a` contained Python and Scalation archives. The report records the linear baseline on p. 22, Bridge on p. 26 and transformed regression on p. 27. The [historical Auto MPG table](../results/historical/auto.csv) records rounded values and the reduction calculated from them. Individual ownership of the archived programs has not been established.

## Collaborative neural study

*Comparison of Neural Networks Performance*, Data Science II, Fall 2025, credits Ruthvik Mankari, Sathwik Katkam, Bibek Shah, Venkat Vivek Panguluri and Muzamil Alishah Mohammed (names as printed). The group report and its numerical summaries are excluded. Individual programming assignments are unknown.

John Miller wrote the simpleNN7 teaching example. The [numerical check](../src/neural_check.py) evaluates its first update using NumPy. The reports, instructional source and original course archives are omitted from this distribution.

## Later experiments

The [new PyTorch study](study.md) trains networks independently of the historical group report. Its software, validation design and scores belong to the later study. The [Python modules](../src/) implement the replay, revised Bridge solver, fold-specific preprocessing, diagnostics and plotting. The [Scala driver](../scala/Bike.scala) independently checks the calendar models with Apache Commons Math. These implementations and their tests were developed after the coursework.

The historical study used [Scalation](https://github.com/scalation/scalation_2.0) and PyTorch. The current regression suite uses [scikit-learn](https://scikit-learn.org/stable/) and [gplearn](https://gplearn.readthedocs.io/). The [data guide](../data/README.md) credits the dataset creators and describes the changes to their data.

The original repository included an incomplete MIT notice, Copyright (c) 2025 Venkata Vivek Panguluri. No repository-wide license is asserted here.
