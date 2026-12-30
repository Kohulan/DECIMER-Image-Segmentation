# Changelog

## [1.7.4](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.7.3...v1.7.4) (2026-12-30)


### Bug Fixes

* the mask expansion kernel follows the drawing on images cut from a page ([#163](https://github.com/Kohulan/DECIMER-Image-Segmentation/issues/163)) ([cad45fa](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/cad45fa2acf730aca19d3874db6019969d214336))

## [1.7.3](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.7.2...v1.7.3) (2026-12-30)


### Bug Fixes

* the weights download never leaves a half-written weights file ([#161](https://github.com/Kohulan/DECIMER-Image-Segmentation/issues/161)) ([6a9df28](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/6a9df284501e049bc6f8c3cc33ce09e4fcf3e3b3))

## [1.7.2](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.7.1...v1.7.2) (2026-12-30)


### Bug Fixes

* cap NumPy below 2.6, which breaks import tensorflow ([9053c9d](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/9053c9d1556428edec0cca6c93b261114f7345af))
* the import no longer hides NumPy's VisibleDeprecationWarning ([60de825](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/60de82569a391bf20f659b2cd3ca3766b0f78a06))


### Documentation

* module docstring and README wording after 1.7.1 ([eff7cbe](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/eff7cbe0e1fdb4ffe3fb0e1ee73e719d43ab2346))
* the NumPy 2.6 break hit Python 3.12 and newer ([08bbb02](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/08bbb02e750ad47a51759f0a4f83c0bf5d4c0d10))

## [1.7.1](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.7.0...v1.7.1) (2026-12-10)


### Bug Fixes

* keep the user's TensorFlow settings at import ([9c62e7b](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/9c62e7bccea08fcdd58c6299d78da7d7429f4ef2))
* leave the logging setup to the application ([a29abb0](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/a29abb0ade0e4ac841bdde3dd3ce780bab7f9b1f))


### Performance Improvements

* count line masks without padding by the kernel length ([0b58d44](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/0b58d4484e5f4f23e8466966d37e6d6bc9435fc1))
* faster line masks on OpenCV 4, same output ([3e5bcc2](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/3e5bcc21ed6ba38738a3b07a905a4c19888aef24))
* line masks with row filters only, 16-bit counts ([f9dd8ac](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/f9dd8ac037dca2d4ee2a5ab7c7c0631ed7fca445))


### Documentation

* remove the Repobeats image ([a596f32](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/a596f32c9b1eaaf6e1a91e6481c3ce0c1d208f33))

## [1.7.0](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.6.0...v1.7.0) (2026-12-09)


### Features

* run on Keras 3 (TF 2.16+) with the same predictions ([6428648](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/64286480b69a5cd8c1e665bff6de389624c12de8))


### Bug Fixes

* findings of the code review ([1525a61](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/1525a61ec6717973be7044a8a5bb67b9913e5092))
* keep the Keras model serializable (get_config of TimeDistributed) ([7e213ae](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/7e213ae18eb432ea1212bdb546641396c87a4e8c))
* leave the oneDNN choice to TensorFlow ([ed7f6e0](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/ed7f6e08c4b8e63148d4e40412a38117fb033525))
* lock the settings change and give each model a full copy ([906b8b1](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/906b8b1a9532ca4d80f5525a35137b1bee1790d7))
* never leave a file call waiting when closing the pages fails ([a81e798](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/a81e798998fa44fb47c931e2ce21afc6b5166b9f))
* open a PDF only once when its pages cannot be batched ([f4a83d2](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/f4a83d24b74d189144719c42b520c7118165cefc))
* set_inference_config() changes only the settings it is given ([6c8d681](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/6c8d6816612d4a9ae6a86b59561932c845428d0b))
* stop loading the old mask code on import; keep its names with a deprecation warning ([97c10d7](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/97c10d76aa07f3a48776f14a86928cd7d0c8b719))
* work with NumPy 2 and OpenCV 5 (HoughLinesP shape) ([e01cb15](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/e01cb159304d2f5f683fcd53c0aae653cee7e7ae))


### Performance Improvements

* batch long files on Keras 3 when it pays ([38dfd13](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/38dfd139ddfda749a5c07bab0d62462365d86f00))
* cut structures out of box-sized masks ([6189d43](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/6189d43946d6090578be60bf176080be32a7f16e))
* expand masks on their boxes and label the page once ([168ce2a](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/168ce2acff397b01ea46786da0fe166f7e296ec8))
* keep masks box-sized inside the model wrapper ([ecf4adc](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/ecf4adccfeb133493bc36b0ea63b8802380c06bb))
* overlap page rendering, the model and post-processing ([f0939c3](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/f0939c3e35eedda76371ed6b4d48b324b65e7803))
* stream PDF pages instead of rendering them all first ([64e885d](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/64e885d41c29f3c9bb212b03e27a3cc9ab4e17a4))


### Documentation

* correct the memory and batching notes ([a9b1d19](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/a9b1d19ecf5e163739559985c568b0597a7aa5cc))
* design for a faster pipeline with identical results ([72c1111](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/72c1111aeb5a578b2a435c4587159c8324aa0325))
* design for TensorFlow 2.12-2.22 support without breaking working setups ([4e025bc](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/4e025bc08ee91f634fd70d6614ca133bb262321a))
* draw the README pictures' text as outlines, so no font is needed ([754dcdc](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/754dcdc3bb4836c820321178fb6e4775365b48d5))
* exact README claims, Speed before Settings, larger banner text ([b222c85](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/b222c85c7249322c9e96b2327939853d92e5f08b))
* footer with an animated coffee cup, © 2021–2026 ([b9296e2](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/b9296e25f51a25ffd4ae94fc83136454e58172df))
* implementation plan for TensorFlow 2.12-2.22 support ([3773695](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/3773695df184c4d3bb58f8f535329da72aac614b))
* implementation plan for the faster pipeline ([509a872](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/509a872816d3d614680854e432ec1d343ce81f6b))
* keep the design notes and plans out of the repository ([31aacd8](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/31aacd8ff6bf7f5c8d775ca8b2badd0fbd40a784))
* pip command as text under the badges; larger banner legend ([c68dbb9](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/c68dbb9abf9b3c86793f7c3bd06834dda50269f8))
* redesign the README for 1.7.0 ([c789804](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/c789804d57f40c35b4f3eebc619e98fd4bd416f9))
* shorter README, lighter pictures, a test for PyPI picture links ([ad6c10a](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/ad6c10adeb2a84736e5a2edff4684425dec5fd35))
* speed and batching ([7e32a73](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/7e32a735e80df78f430af6b359ed3a323706c13f))
* supported versions, upgrade note, notebook without PyMuPDF, correct model DOI ([bdbce61](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/bdbce612900f361b0aba277c01f009231e65d729))

## [1.6.0](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.5.0...v1.6.0) (2026-10-25)


### Features

* add return_page_numbers parameter to segment_chemical_structures_from_file ([428cc2a](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/428cc2a01a10d536a60c92a880672660a2f18952))
* optimize code for mask expansion and model loading ([1457bc3](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/1457bc3e81770b5108b12cb8d1a4bd295129f791))
* read PDFs with pypdfium2 by default, PyMuPDF (AGPL-3.0) as an optional backend ([8c90680](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/8c906803f3c4a10cc8a956067b920383e23a39bd))


### Bug Fixes

* COCO_MODEL_URL to new download link ([6314ade](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/6314ade540b667f87cd995f63986d34c91c78ea6))
* default model download location ([d215c41](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/d215c4190a8ea7d630ad683ed750d5748f071f19))
* download and load the model on first use, not on import ([37da1cc](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/37da1cc56748c03371d86e911283aa9eabeae00a))
* draw PDF form fields with pypdfium2, close pages and bitmaps, accept both CLI spellings ([a7ec7ad](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/a7ec7ada6e3e375019e8946a193c97d0735241ec))
* improve thread safety in PDF loading by using separate document handles per thread ([44c7fe5](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/44c7fe5a6a81cdc002c2ff9eee54519febbfba72))
* linting ([c175225](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/c175225675851ae1e6ca3fff1ac69d650a47878e))
* load model when startup ([a26cb05](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/a26cb0576ee38e38e34f418ba176d68ac5d75958))
* load model when startup ([80a281b](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/80a281ba7b2c60fab519ebae5b537d01c4795b27))
* load model when startup with pystow ([b6b130f](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/b6b130f94adfc9e2a33edcb4f330250efe50c558))
* make PyMuPDF (AGPL-3.0) an optional dependency, imported only for PDFs ([6575a46](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/6575a46894859483a61d9b152a697f620ee51359))
* path issues in pystow ([fea47e7](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/fea47e77e2b4fbb93dd8cc147afb4c27fb22e2ab))
* remove unused imports ([d259150](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/d25915081c9d647f1e316e76bafb1cd2431da258))
* Revise README for clarity and improved presentation ([94927fe](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/94927fea13cb7f121dcfbb277fbe3ac688031dfe))
* stop MaskRCNN.detect() leaking memory on every call (predict_on_batch) ([39efb51](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/39efb518b98a114a53047e02fb98ae33668d5ef2))
* Zenodo model download ([12c011c](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/12c011ce893aa5270649613631c8eac80e5512cd))


### Documentation

* document return_page_numbers in the README ([5364a51](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/5364a51963f818aa1cc61c711170c3b6c7a8378c))
* README sentence about the missing PyMuPDF ImportError back in its paragraph ([3b44ce6](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/3b44ce626a2e3acdc38994f0e885f87165029084))

## [1.5.0](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.4.0...v1.5.0) (2025-07-17)


### Features

* get bbox decimer_segmentation.py ([95802ab](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/95802abaf52c96cd16b1beba0ebe9b5ca8bbfdb0))
* Segmentation optimization ([e06fc72](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/e06fc7246ce6cc0f7d364f28ab130db43a438743))


### Bug Fixes

* added PyPDF2 to requirements.txt and setup.py. Replaces frizt to PyMuPDF in import ([04bde0f](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/04bde0f10187601122a1c1fd1c97d06ad08da043))
* dependencies ([3fcd42a](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/3fcd42ad2d388404dc802d9710726cd0cb661672))
* map_fn tensorflow ([5009caa](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/5009caaa3edf1672058ec898a28c34f664114f2d))
* pymudf and version bump ([037d738](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/037d738e0b0092b42c29e13d2ebb9aa36f2174a0))
* release please ([ea10e6e](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/ea10e6e89b176c81f1d60d87ae47c6728821ff53))
* remove unused imports ([e5e7fe3](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/e5e7fe3ca3f2f0a8924be0c7910aea9232f31d55))
* run on GPU model.py ([1d1f66d](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/1d1f66d011bf25dfe09f603851163c17c3228608))

## [1.4.0](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.3.0...v1.4.0) (2024-02-15)


### Features

* duplicate mask removal ([a86c01f](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/a86c01fb7a3e63d3cc15be62dfab5564d7053256))
* duplicate mask removal ([52d566a](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/52d566ac8fceb64b2a9fe3660f9149da48281159))
* improved line detection ([8143111](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/814311111c0daa410ebc0ff92dfb84ff96f8bbb7))


### Bug Fixes

* broken final exclusion mask ([1f6a8d9](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/1f6a8d988a7f6eafbcac4afb253c6fecbf82ee11))
* decimer-segmentation improved model ([7bd9601](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/7bd9601ce55a7cf6a6506362d5d804fdb1a8e78b))
* exclusion mask output, remove visualisations usedfor debugging ([7206849](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/7206849aa39b07f5851fce5a54bfc48984467d66))
* modify line detection minimal length ([411d663](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/411d663c2b4528ebfc51412b63068205817b4123))
* remove unnecessary import ([10a0b58](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/10a0b585c36cd7223c5abecd8f8d71f421e32147))
* test mask expansion ([832f3bb](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/832f3bb171d052d8acf621da0f86937d7f9ff48e))

## [1.3.0](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.2.5...v1.3.0) (2023-11-20)


### Features

* delete more deprecated mask expansion code ([45e0b97](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/45e0b970f3cf1c0b89421c478bc9a6ce23bd0217))
* delete tests of deleted functions ([99d1b38](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/99d1b3849aba7abe7588d489486f4862ebd158f4))
* new seed pixel determination ([2ef9a5e](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/2ef9a5e7e406407b09e1197f1c0defc2be1250bb))
* remove deprecated expansion code ([1ca862f](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/1ca862f0237134b935d5d32151129d0045057f4c))
* speed-up scikit-image and avoiding loops ([fd874a3](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/fd874a34ec9045b8ab116c34f1821479397e5e10))
* Update demonstration notebook ([e648541](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/e6485410fcebe72ef50b26d4a335d151db42de67))
* update dependencies ([60358c9](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/60358c9f9cc4fd29184d78c84718cb454b8cbfaf))
* Update link to download new model ([28c3397](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/28c33975d1538f6920321f03cc638d38e96f7dd9))


### Bug Fixes

* table line exlusion with connected object detection ([e2f38d7](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/e2f38d7b646fefc39b3401d49fd9a54707ddeb20))
* tests for mask expansion ([3ec8239](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/3ec8239db46b1d92faa89a15e3e1319462f04502))
* update model link README.md ([c5b2cd3](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/c5b2cd3d04133aeaee41ee9fb6a0d263154abb7e))

## [1.2.5](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.2.4...v1.2.5) (2023-10-19)


### Bug Fixes

* adapt seed pixel determination test according to changes ([337775d](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/337775d34b536ee79aa63e7b0153aae7c49b229d))
* do not return empty segments ([f1deb46](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/f1deb4606627fd96c43ec8527c5287e0823f5905))
* don't use pixels from exclusion mask as seed pixels ([fe96aa9](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/fe96aa91af94c2c8b650ae8d3215a3b497af7469))

## [1.2.4](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.2.3...v1.2.4) (2023-10-19)


### Bug Fixes

* expansion crash when no structures have been detected [#95](https://github.com/Kohulan/DECIMER-Image-Segmentation/issues/95) ([1242a67](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/1242a676de2ba970d074be151b8b1865b608f8d5))

## [1.2.3](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.2.2...v1.2.3) (2023-09-21)


### Bug Fixes

* test-commit ([33fd1b7](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/33fd1b70cc021aac0334e29cf85c312ea50fd42f))

## [1.2.2](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.2.1...v1.2.2) (2023-09-21)


### Bug Fixes

* remove wrong version specification ([b997b43](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/b997b43c7cbb1f581f576a3a6e4fc50fc8aeb2d4))
* stable version specification for ([22b1a51](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/22b1a51a1e90c0b10848cbddbf03a0852548afc3))
* trigger pypi release on release ([7b1eb37](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/7b1eb37efe32473e4268205953aa82d3c3e5518f))

## [1.2.1](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/v1.2.0...v1.2.1) (2023-09-21)


### Bug Fixes

* GH action for pypi releases ([ce4c3b9](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/ce4c3b940d4c9763f6fb352c7cc4bf5895185d2a))

## [1.2.0](https://github.com/Kohulan/DECIMER-Image-Segmentation/compare/1.1.4...v1.2.0) (2023-09-19)


### Features

* adaptive line kernel based on structure size ([2f2fe8e](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/2f2fe8e350b6f88eeda2fa9d2c20967283ef0bb6))
* function to get mean size from bboxes ([70a5b2b](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/70a5b2b66a29dda2e63308e0c24b57093eaefb76))
* GH Action for automated Pypi releases ([dbc55f6](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/dbc55f64ba91899b542ffe5e007ae23ba570d892))


### Bug Fixes

* formatted with black ([b7c7417](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/b7c74173fa62f7f5a880fe85069a7942783d296a))
* linter appeasement ([79c89ca](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/79c89ca4898edca0ad0552ae6681d379198fa426))
* lower relative threshold for kernel for line detection ([1aa4deb](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/1aa4debe8557e8ef379db0b52823e8f5d0dd1ed8))
* max instead of mean structure size for line kernels ([227c452](https://github.com/Kohulan/DECIMER-Image-Segmentation/commit/227c4527cfeb5407daa7b041eb221ff5913420f8))
