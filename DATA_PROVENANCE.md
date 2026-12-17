# Data provenance and attribution

## Primary publication

Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

The study published anonymized records for 40,060 resort-hotel bookings and 79,330 city-hotel bookings scheduled to arrive between 1 July 2015 and 31 August 2017.

## Merged data edition

Mostipak, J. (2020). *Hotel booking demand* [Merged dataset]. Kaggle. https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

The Kaggle description credits Thomas Mock and Antoine Bichat for preparing data for the 11 February 2020 TidyTuesday project: https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11

The Kaggle listing declares Creative Commons Attribution 4.0 International (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

Verified the Kaggle listing's license, filename, 32 fields, and approximate 16.86 MB size on 17 December 2026. The local source is the course project attachment, which matches these properties and the original publication's combined booking count. We did not obtain a fresh Kaggle download for a byte-for-byte comparison.

## Data file supplied with the project

- Filename: `hotel_bookings.csv`
- Size: 16,855,599 bytes
- Dimensions: 119,390 rows × 32 columns (excluding the header row)
- SHA-256: `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`
- Source data untouched by analysis.

The source contains anonymized booking attributes, not names or contact details. This project adds missing-value treatments, derived dates, guest and night counts, value proxies and quality flags to `hotels_cleaned.csv`; `scored_test.csv` contains a historical held-out subset and model outputs. The data attribution applies to these transformed files as well. The educational model artifacts are not a claim of deployment or realized savings.
