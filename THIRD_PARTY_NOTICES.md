# Third-party material

The root MIT license applies to project-owned code and documentation.
It does not replace the licenses of the following reference code or datasets.

| Material | Location | License / attribution |
| --- | --- | --- |
| MeanFlow author reference | reference_sources/baselines/meanflow | CC BY-NC-SA 4.0; see its LICENSE |
| AlphaFlow author reference | reference_sources/baselines/alphaflow | Snap Inc. Non-Commercial License; see its LICENSE.txt |
| Shortcut Models author reference | reference_sources/baselines/shortcut | MIT, Kevin Frans; see its LICENSE |
| Improved Mean Flows author reference | reference_sources/baselines/imf | MIT, Yiyang Lu; see its LICENSE |
| UCI optical recognition digits | src/shortcuts/assets/digits.csv.gz | CC BY 4.0; E. Alpaydin and C. Kaynak; see assets/README.md |

The reference files are kept for objective/gradient parity tests and source
attribution. Their repositories, exact commits, URLs and SHA256 hashes are in
reference_sources/baselines/manifest.json. They are not installed as part of the
Python package. Retain their original license files when redistributing them.

CIFAR-10, Fashion-MNIST and the Inception metric network are downloaded separately
on explicit request; they are not included in Git or covered by this MIT license.
The data loaders and metric module identify their upstream sources and checksums.
