# QAEI-Coursework-LHR to BOS

This repository contains the Python code developed for the QAEI 2026 coursework, assessing the environmental impacts of a legacy airline operating the London Heathrow (LHR) to Boston (BOS) route using an Airbus A321neo.
## Input Data
The programme requires the QAEI coursework input data, stored in a directory named QAEI_Data.

The directory must contain the following subdirectories:
- Emissions
- GC_Output
- QAEI_Contrails
The programme uses the ATLANTIC dataset for the LHR–BOS route. The input data are not included in this repository and must be obtained separately.
## Running the Code
The programme was developed and tested using Python 3.12 in a Conda environment.

Place main.py and the QAEI_Data directory in the same working directory.

Open a terminal and navigate to that directory:
`cd "path\to\your\coursework\folder"`
Run the programme using:
`python main.py QAEI_Data`
The programme first runs the basic assessment and saves the results in Results_Basic. It then runs the advanced assessment and saves the results in Results_Advanced.

An internet connection may be required for the advanced CoCiP simulations when the required ERA5 meteorological data and simulation results are not already cached.
