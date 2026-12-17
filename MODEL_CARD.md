# Model card for the generalized neural operator for sewer hydraulics

## Model description

This neural operator approximates solutions of the one-dimensional Saint-Venant equations for circular sewer pipes. Each of its 14 branches uses Fourier features and a feedforward neural network for a specific nominal pipe diameter.

## Intended use

The model estimates current water depth and flow rate at a specified location along a pipe. It requires pipe diameter, length, slope, Manning’s roughness coefficient, and five minutes of water depth data at both ends, including the current readings.

## Training data

More than 3 billion data points were generated through synthetic hydraulic simulations covering nearly 700,000 scenarios across 2,871 pipe configurations. Preprocessing reduced the proportion of shallow and near-steady flows to emphasize dynamic conditions.

## Evaluation

The study evaluated four test pipes and a 485-pipe network in Hong Kong. For the fully monitored network scenario, the [tutorial](https://github.com/ruozhoulin/Generalized-Neural-operator-for-Sewer-Hydraulics/blob/main/tutorial.ipynb) reports normalized mean absolute errors of 0.32% for depth and 0.18% for flow rate relative to the numerical solver. The depth metric includes both endpoints, where current depths are also model inputs.

## Limitations

The model supports only the 14 trained diameters. Missing boundary depths require separate estimation. Performance may vary for underrepresented flow conditions.

See the accompanying manuscript and Supplementary Information for details.
