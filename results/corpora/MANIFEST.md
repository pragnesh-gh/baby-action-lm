# Corpora manifest (ticket 08)

Seed 42 for every random choice. Built by `scripts/build_corpora.py`. Files are in `outputs/corpora/` (git-ignored).

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `tokenizer_T1.txt` | 16,661,644 | `57562e7b5435d744d97cc4af1777f432cb21056723e99ce47111c72d1c5efbae` |
| `C_pretrain.txt` | 20,376,721 | `da7e01095942a77c90ebe40026e68c464e6de482e31ca7ab307f73bf5e8441ee` |
| `B_pretrain.txt` | 20,376,721 | `54e56c6316bf26e48d2b8d9a5624cbd31f69d4d5a31af8d948b01eb99e537370` |
| `A_pretrain.txt` | 2,103,298 | `8f496b135baeaac0c69c4ad8e92b68b25a767c4789558e876f84a3234614fa7c` |
| old `corpus_A.txt` (NFKC-cleaned, for reference) | 2,074,018 | `6cb7efdba0f56ad79e4d44e9a7761b8faaa0ab4e72eb1368e86381321248f3a6` |
| old `corpus_B.txt` (NFKC-cleaned, for reference) | 20,306,292 | `cacba5e284291c18eff03853edac7f3246408876fb700d2b5f3f588d7432ebe5` |

Held-out commands for the leakage check: 1832 (validation 871 + eval 961). Task text: 14507 of 15644 rendered train examples (7822 train rows x 2 formats: json_v2, func_v1; prompt v2 without tool list).

## tokenizer_T1.txt parts

| Part | Target bytes | Bytes |
|---|---|---|
| gutenberg_ab | 6,000,000 | 5,999,949 |
| mobile_actions_train | 5,000,000 | 4,999,967 |
| fineweb_edu | 3,000,000 | 2,997,156 |
| modern_gutenberg | 1,000,000 | 999,949 |
| common_voice | 800,000 | 782,773 |
| massive | 400,000 | 389,151 |
| sgd | 300,000 | 294,619 |
| android_control | 200,000 | 198,065 |

Parts are in the order above, joined by a blank line; no `<|doc|>` separators (G08-3). FineWeb-Edu, modern Gutenberg and Common Voice are taken from the text that is in C.

## C_pretrain.txt parts

Total 20,376,721 bytes = B_pretrain.txt (20,376,721).

| Part | Bytes | Share |
|---|---|---|
| gutenberg_b_kept | 9,951,487 | 48.8% |
| modern_gutenberg | 3,069,538 | 15.1% |
| common_voice | 1,539,281 | 7.6% |
| fineweb_edu | 5,842,139 | 28.7% |

Dropped B books (whole books, seed 42, target 50% of B's book bytes; dropped 10,424,912 of 20,376,261 = 51.2%):
pg84 (421,281 B), pg16328 (239,651 B), pg4085 (1,081,461 B), pg1513 (144,133 B), pg2160 (853,559 B), pg394 (392,484 B), pg5197 (1,255,907 B), pg7241 (547,824 B), pg16389 (447,711 B), pg37106 (1,042,714 B), pg6761 (958,296 B), pg2641 (387,208 B), pg1259 (1,419,368 B), pg2701 (1,233,315 B)

Kept B books: pg1260, pg6593, pg1661, pg16865, pg100, pg1342

Modern fill shares: modern Gutenberg 30%, Common Voice 15%, FineWeb-Edu the rest (whole documents; the last FineWeb-Edu document is cut so C is exactly B's size). Document order shuffled with the seed.

## Sources

| Source | Licence | URL / location | Revision or hash | 8-gram lines dropped | NFKC would change (chars) |
|---|---|---|---|---|---|
| gutenberg_ab | public domain (pre-1929 Project Gutenberg texts) | <--gutenberg-dir>/raw_a and raw_b (the original A/B downloads)<br>https://www.gutenberg.org/ebooks/100<br>https://www.gutenberg.org/ebooks/11 … (all below) | pg100 sha256 4d162c7fe2cdf1d6f7a9f60e1e0fa5b481d1469b6eae131f048ee81f89d38468<br>pg11 sha256 5b1120417fffa1d2c3e883eca45981eb745ece6f9cf38a1bf937b45741d2fd94<br>pg1259 sha256 7450eb883b8c1d6b3fe5a642e9c7585c7d1b159c6423b97deb7b83676dfb99b2 … (all below) | 0 | 9 |
| modern_gutenberg | public domain in the US (per title below) | https://gutenberg.pglaf.org/cache/epub/18137/pg18137.txt<br>https://gutenberg.pglaf.org/cache/epub/20727/pg20727.txt<br>https://gutenberg.pglaf.org/cache/epub/20728/pg20728.txt … (all below) | pg18137 sha256 78b578970fee57e6bba833c555293a9c361ed8d7ca254efdfc1cfeeecd5bf8de<br>pg20727 sha256 760a52790508657d53cdab189ced5c7577310803d6ff225825aeac17b268cf71<br>pg20728 sha256 fe715925af491a6cac73d31c8a0cae3f63f0303d40fe0e9524cc1a0a0cfef3bd … (all below) | 0 | 4 |
| fineweb_edu | ODC-By 1.0 (dataset card); CommonCrawl terms of use | https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu (sample-10BT, streamed, shuffle seed 42, buffer 10000) | revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9<br>pool sha256 de22c8921094b46688f65768feb0747144d8f05e3ea75854520170ff58d72c65 | 1 | 645 |
| common_voice | CC0 1.0 (server/data/en/LICENSE) | https://raw.githubusercontent.com/common-voice/common-voice/a15d5c520200d0369cd9f5adf17fcbb4e54847b7/server/data/en/sentence-collector.txt | sha256 31ac8e200449ebd7aee4a8c6bd16d4dafd076cf11f7c3efe1035f0283712d136 | 0 | 3 |
| massive | CC BY 4.0 (AmazonScience/massive card; the mteb mirror is tagged Apache-2.0, the original's licence applies) | https://huggingface.co/api/datasets/mteb/amazon_massive_intent/parquet/en/train/0.parquet | sha256 4fc1db8d735474a28949641103e4dd817366437dfa47b273c1b8bc19304fdf23 | 1 | 0 |
| sgd | CC BY-SA 4.0 (README and LICENSE.txt) | https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_001.json<br>https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_002.json<br>https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_003.json … (all below) | dialogues_001.json sha256 5ce28a6e656bc88c1da29c983d243d5a81eb37de92698da3864d1cf02894ca24<br>dialogues_002.json sha256 56a06f9762593b27f5b34225de4ce37da5e83c9c5747e56bca2899f147d88b3e<br>dialogues_003.json sha256 aae3d8d141c8c36bc5268ca573044b4e82d4534947c169d951a1f229b9852029 … (all below) | 3 | 0 |
| android_control | Apache-2.0 (google-research android_control README); text mirror ckg/AndroidControlParsed-20k is tagged MIT | https://huggingface.co/api/datasets/ckg/AndroidControlParsed-20k/parquet/default/train/0.parquet | sha256 813e630954189c7a438cd1d97ddf7317164136cd217ad00e5400f4264ae2a779 | 1 | 182 |

- fineweb_edu: Text kept as published (FineWeb-Edu is already extracted); only CRLF to LF and strip.
- android_control: One goal per episode (the 'instruction' message), first parquet shard only.

### Every download and pin

- **gutenberg_ab**
  - <--gutenberg-dir>/raw_a and raw_b (the original A/B downloads)
  - https://www.gutenberg.org/ebooks/100
  - https://www.gutenberg.org/ebooks/11
  - https://www.gutenberg.org/ebooks/1259
  - https://www.gutenberg.org/ebooks/1260
  - https://www.gutenberg.org/ebooks/1342
  - https://www.gutenberg.org/ebooks/145
  - https://www.gutenberg.org/ebooks/1513
  - https://www.gutenberg.org/ebooks/16328
  - https://www.gutenberg.org/ebooks/16389
  - https://www.gutenberg.org/ebooks/1661
  - https://www.gutenberg.org/ebooks/16865
  - https://www.gutenberg.org/ebooks/2160
  - https://www.gutenberg.org/ebooks/2641
  - https://www.gutenberg.org/ebooks/2701
  - https://www.gutenberg.org/ebooks/37106
  - https://www.gutenberg.org/ebooks/394
  - https://www.gutenberg.org/ebooks/4085
  - https://www.gutenberg.org/ebooks/43
  - https://www.gutenberg.org/ebooks/5197
  - https://www.gutenberg.org/ebooks/6593
  - https://www.gutenberg.org/ebooks/6761
  - https://www.gutenberg.org/ebooks/7241
  - https://www.gutenberg.org/ebooks/84
  - `pg100 sha256 4d162c7fe2cdf1d6f7a9f60e1e0fa5b481d1469b6eae131f048ee81f89d38468`
  - `pg11 sha256 5b1120417fffa1d2c3e883eca45981eb745ece6f9cf38a1bf937b45741d2fd94`
  - `pg1259 sha256 7450eb883b8c1d6b3fe5a642e9c7585c7d1b159c6423b97deb7b83676dfb99b2`
  - `pg1260 sha256 bf3fa2b39e8e338e53c53f2e1dbcdcf49d44cb6b2ec430e919b96657e8a0a757`
  - `pg1342 sha256 6dfd7d1c42c011179aa4c92c67e33060df62a3e2ce45a124abb3afa1b7a2b6dd`
  - `pg145 sha256 3af7b8dde0fa9c056d9fc40d231343eda6af64de730528d0a7f50f997ab5d27d`
  - `pg1513 sha256 8382a05336065d1b0dd01bf3b55c16644b04a798888f4ba01999dd057086c11a`
  - `pg16328 sha256 7ce093c67127424cff207ffc450a75d6c3f6323aea2b477942d603e5f4b8ffb5`
  - `pg16389 sha256 703a0dc34b7435fd5a2c29a6a29b58c65149284c90ae4335911316a362c784f7`
  - `pg1661 sha256 ff3c1da28ed894f631ff3799cd2e25c1606921199a4bae5d95e4cd0385ed91cc`
  - `pg16865 sha256 70d020d3ed0e07af499924ebbcbb9e44d51c8cc8cddd2d040a2e791932f4085d`
  - `pg2160 sha256 341b9bd59cfd214dbcb0e62f49620413c16da37a9bdef2d2e05a85854a9220c1`
  - `pg2641 sha256 3b843d60d770c7af4182eb8382d7ee64858334823d880c66349cdf2f88b990b0`
  - `pg2701 sha256 e3a08e95bff98265053713fc44a44e990d750724b043c2be04a069d046560dc4`
  - `pg37106 sha256 499f0e64a9719a08355dd6b861b314fa17fbc8514afd7a26a16ad1e0f42fb4ef`
  - `pg394 sha256 ccb9ec7d168c57991e27afe72fd57f2a68f0a64e43c1a147c3d545d2049c87c0`
  - `pg4085 sha256 ee74ecf54ec99960672e6badae260495e11bacd00404841838e765dd6ef06c07`
  - `pg43 sha256 abd622ce6186b16b401918748630d4a951c9112e88b22454450c9db43b8bd14b`
  - `pg5197 sha256 628e79b7b7e70e6fb59ab443be3c1255004f65c74247611ce61af861a2e20605`
  - `pg6593 sha256 233c6b30aaec00271103b99ebd2c4d9c3c17abb3f1b741139dd15531f5aa4441`
  - `pg6761 sha256 43ad0c351a0fcc733804c99465267c4b674beb9698df0a907dae4125ccf1b593`
  - `pg7241 sha256 bbbfac2fb0e9dc7bae9cb582ed3ed2e72529902da600cf6b77c56bbde73227d0`
  - `pg84 sha256 e8fc9c40cff8167688366e272bb328b612a8ba98f296be8e73b825b3b46db677`
- **modern_gutenberg**
  - https://gutenberg.pglaf.org/cache/epub/18137/pg18137.txt
  - https://gutenberg.pglaf.org/cache/epub/20727/pg20727.txt
  - https://gutenberg.pglaf.org/cache/epub/20728/pg20728.txt
  - https://gutenberg.pglaf.org/cache/epub/19445/pg19445.txt
  - https://gutenberg.pglaf.org/cache/epub/32154/pg32154.txt
  - https://gutenberg.pglaf.org/cache/epub/32032/pg32032.txt
  - https://gutenberg.pglaf.org/cache/epub/41562/pg41562.txt
  - https://gutenberg.pglaf.org/cache/epub/50022/pg50022.txt
  - https://gutenberg.pglaf.org/cache/epub/50999/pg50999.txt
  - https://gutenberg.pglaf.org/cache/epub/16921/pg16921.txt
  - https://gutenberg.pglaf.org/cache/epub/18458/pg18458.txt
  - https://gutenberg.pglaf.org/cache/epub/19145/pg19145.txt
  - https://gutenberg.pglaf.org/cache/epub/31979/pg31979.txt
  - https://gutenberg.pglaf.org/cache/epub/21279/pg21279.txt
  - https://gutenberg.pglaf.org/cache/epub/32040/pg32040.txt
  - https://gutenberg.pglaf.org/cache/epub/50819/pg50819.txt
  - https://gutenberg.pglaf.org/cache/epub/51082/pg51082.txt
  - https://gutenberg.pglaf.org/cache/epub/68377/pg68377.txt
  - https://gutenberg.pglaf.org/cache/epub/61259/pg61259.txt
  - https://gutenberg.pglaf.org/cache/epub/72572/pg72572.txt
  - https://gutenberg.pglaf.org/cache/epub/59316/pg59316.txt
  - https://gutenberg.pglaf.org/cache/epub/14314/pg14314.txt
  - `pg18137 sha256 78b578970fee57e6bba833c555293a9c361ed8d7ca254efdfc1cfeeecd5bf8de`
  - `pg20727 sha256 760a52790508657d53cdab189ced5c7577310803d6ff225825aeac17b268cf71`
  - `pg20728 sha256 fe715925af491a6cac73d31c8a0cae3f63f0303d40fe0e9524cc1a0a0cfef3bd`
  - `pg19445 sha256 ed6067374317f8f6c42ef5bc8490489931e1b56a811b00da1821ecdc05add609`
  - `pg32154 sha256 bbdf63a1f122510fa421f38d270eb376a7e348185c59a6f252e877c980b646d3`
  - `pg32032 sha256 1deb05b5a08ff0454ffe285d999ed8fd6c281c6a480667162afe6848766f99d0`
  - `pg41562 sha256 414d44f4e670f6534d0f5b825d158df373e990f76b0e1150fd38b675787ea0f1`
  - `pg50022 sha256 4b79e8f55ca7b78322b8cf831848acc7cb208e6b5bd5480a1001a63d93af6dac`
  - `pg50999 sha256 c43ff98036b8adf03206b8a5e27f50924f45d437b40b6e82c815492e56d045e9`
  - `pg16921 sha256 7563db689b57dec5f099e58cff04bc441d47c17279c92d5a37b9aff5a2a1c4fd`
  - `pg18458 sha256 510d64ed8d454e9d141d8e8348ec0af1ff38afaa125966d3b7c23ea3bb784113`
  - `pg19145 sha256 c0dadced06fd7f43cb0820c1236c20cdd8510582cd16ec9ce1eb9783617ebc57`
  - `pg31979 sha256 1976039690777e4005ceb2e08c02fb5170bf27b4b2953f20a932f03fb2f81f68`
  - `pg21279 sha256 5e77154c8bd250b05531330d7f334fedaf89fe3a87d26ae559768cc6e563fc0b`
  - `pg32040 sha256 e131c760a3555df2c33cff1685f3bd9cb34e0093b92632f77a70fcef03c23cfc`
  - `pg50819 sha256 4c0b0921526a93895cbfe526241a7a97f1283f68225a94792e315e41edeb72bc`
  - `pg51082 sha256 df4ab6f7933469a8b82981a6b51010b1f5c3e8a264280c9c0d9b3393e4f3de32`
  - `pg68377 sha256 0628cdc143b11a1946942aa922f179f4504754b81811b9abcfaa70e395c159b1`
  - `pg61259 sha256 2d811f04582731bcd7c7a415b4d656f22a83baf4e467fc8d754f94760743dca5`
  - `pg72572 sha256 35c9a1745c106938ce0364653f0c865945f5ee3e0745b75d32f5e49b5bd534f3`
  - `pg59316 sha256 ee4c66e2741cc870dc405b442cb2e01c45defc37b43c9e565722e4d9e5438fee`
  - `pg14314 sha256 e8a6668eafc4177158621a205c34f22db6d509508195aca74e65157a1911ccc3`
- **fineweb_edu**
  - https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu (sample-10BT, streamed, shuffle seed 42, buffer 10000)
  - `revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`
  - `pool sha256 de22c8921094b46688f65768feb0747144d8f05e3ea75854520170ff58d72c65`
- **common_voice**
  - https://raw.githubusercontent.com/common-voice/common-voice/a15d5c520200d0369cd9f5adf17fcbb4e54847b7/server/data/en/sentence-collector.txt
  - `sha256 31ac8e200449ebd7aee4a8c6bd16d4dafd076cf11f7c3efe1035f0283712d136`
- **massive**
  - https://huggingface.co/api/datasets/mteb/amazon_massive_intent/parquet/en/train/0.parquet
  - `sha256 4fc1db8d735474a28949641103e4dd817366437dfa47b273c1b8bc19304fdf23`
- **sgd**
  - https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_001.json
  - https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_002.json
  - https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_003.json
  - https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_004.json
  - https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/train/dialogues_005.json
  - `dialogues_001.json sha256 5ce28a6e656bc88c1da29c983d243d5a81eb37de92698da3864d1cf02894ca24`
  - `dialogues_002.json sha256 56a06f9762593b27f5b34225de4ce37da5e83c9c5747e56bca2899f147d88b3e`
  - `dialogues_003.json sha256 aae3d8d141c8c36bc5268ca573044b4e82d4534947c169d951a1f229b9852029`
  - `dialogues_004.json sha256 4f4aa821e01d7d9efd44c2e89264d37e428045e7058bf3b3c6be0eaec09eddce`
  - `dialogues_005.json sha256 e19563efc34dead580435331d39ec3183c79230fa361b2e2d79035af242dd90b`
- **android_control**
  - https://huggingface.co/api/datasets/ckg/AndroidControlParsed-20k/parquet/default/train/0.parquet
  - `sha256 813e630954189c7a438cd1d97ddf7317164136cd217ad00e5400f4264ae2a779`

## Modern Gutenberg titles (G08-2)

| PG | Title | Licence basis | In C | SHA-256 |
|---|---|---|---|---|
| [18137](https://www.gutenberg.org/ebooks/18137) | Little Fuzzy, H. Beam Piper (1962) | PG clearance only: Gutenberg distributes it as US public domain, but the file has no renewal note; not verified here | no | `78b578970fee57e6bba833c555293a9c361ed8d7ca254efdfc1cfeeecd5bf8de` |
| [20727](https://www.gutenberg.org/ebooks/20727) | The Cosmic Computer, H. Beam Piper (1963) | US copyright not renewed (PG transcriber note) | no | `760a52790508657d53cdab189ced5c7577310803d6ff225825aeac17b268cf71` |
| [20728](https://www.gutenberg.org/ebooks/20728) | Space Viking, H. Beam Piper (Analog 1962-63) | US copyright not renewed (PG transcriber note) | yes | `fe715925af491a6cac73d31c8a0cae3f63f0303d40fe0e9524cc1a0a0cfef3bd` |
| [19445](https://www.gutenberg.org/ebooks/19445) | Omnilingual, H. Beam Piper (Astounding 1957) | US copyright not renewed (PG transcriber note) | no | `ed6067374317f8f6c42ef5bc8490489931e1b56a811b00da1821ecdc05add609` |
| [32154](https://www.gutenberg.org/ebooks/32154) | The Variable Man, Philip K. Dick (1953) | US copyright not renewed (PG transcriber note) | no | `bbdf63a1f122510fa421f38d270eb376a7e348185c59a6f252e877c980b646d3` |
| [32032](https://www.gutenberg.org/ebooks/32032) | Second Variety, Philip K. Dick (1953) | US copyright not renewed (PG transcriber note) | yes | `1deb05b5a08ff0454ffe285d999ed8fd6c281c6a480667162afe6848766f99d0` |
| [41562](https://www.gutenberg.org/ebooks/41562) | The Hanging Stranger, Philip K. Dick (1953) | US copyright not renewed (PG transcriber note) | yes | `414d44f4e670f6534d0f5b825d158df373e990f76b0e1150fd38b675787ea0f1` |
| [50022](https://www.gutenberg.org/ebooks/50022) | The Wailing Asteroid, Murray Leinster (1960) | US copyright not renewed (PG transcriber note) | no | `4b79e8f55ca7b78322b8cf831848acc7cb208e6b5bd5480a1001a63d93af6dac` |
| [50999](https://www.gutenberg.org/ebooks/50999) | Med Ship Man, Murray Leinster (Galaxy 1963) | US copyright not renewed (PG transcriber note) | no | `c43ff98036b8adf03206b8a5e27f50924f45d437b40b6e82c815492e56d045e9` |
| [16921](https://www.gutenberg.org/ebooks/16921) | Plague Ship, Andre Norton (1956) | PG clearance only: Gutenberg distributes it as US public domain, but the file has no renewal note; not verified here | yes | `7563db689b57dec5f099e58cff04bc441d47c17279c92d5a37b9aff5a2a1c4fd` |
| [18458](https://www.gutenberg.org/ebooks/18458) | Star Born, Andre Norton (1957) | US copyright not renewed (PG transcriber note) | yes | `510d64ed8d454e9d141d8e8348ec0af1ff38afaa125966d3b7c23ea3bb784113` |
| [19145](https://www.gutenberg.org/ebooks/19145) | The Time Traders, Andre Norton (1958) | US copyright not renewed (PG transcriber note) | no | `c0dadced06fd7f43cb0820c1236c20cdd8510582cd16ec9ce1eb9783617ebc57` |
| [31979](https://www.gutenberg.org/ebooks/31979) | The Tunnel Under the World, Frederik Pohl (Galaxy 1955) | US copyright not renewed (PG transcriber note) | yes | `1976039690777e4005ceb2e08c02fb5170bf27b4b2953f20a932f03fb2f81f68` |
| [21279](https://www.gutenberg.org/ebooks/21279) | 2 B R 0 2 B, Kurt Vonnegut (Worlds of If 1962) | US copyright not renewed (PG transcriber note) | yes | `5e77154c8bd250b05531330d7f334fedaf89fe3a87d26ae559768cc6e563fc0b` |
| [32040](https://www.gutenberg.org/ebooks/32040) | Diplomatic Immunity, Robert Sheckley (Galaxy 1953) | US copyright not renewed (PG transcriber note) | yes | `e131c760a3555df2c33cff1685f3bd9cb34e0093b92632f77a70fcef03c23cfc` |
| [50819](https://www.gutenberg.org/ebooks/50819) | A Bad Day for Sales, Fritz Leiber (Galaxy 1953) | US copyright not renewed (PG transcriber note) | yes | `4c0b0921526a93895cbfe526241a7a97f1283f68225a94792e315e41edeb72bc` |
| [51082](https://www.gutenberg.org/ebooks/51082) | Coming Attraction, Fritz Leiber (Galaxy 1950) | US copyright not renewed (PG transcriber note) | yes | `df4ab6f7933469a8b82981a6b51010b1f5c3e8a264280c9c0d9b3393e4f3de32` |
| [68377](https://www.gutenberg.org/ebooks/68377) | Let's Get Together, Isaac Asimov (1956) | US copyright not renewed (PG transcriber note) | yes | `0628cdc143b11a1946942aa922f179f4504754b81811b9abcfaa70e395c159b1` |
| [61259](https://www.gutenberg.org/ebooks/61259) | The Telephone in America, Bell Telephone System (c. 1955) | PG clearance only: Gutenberg distributes it as US public domain, but the file has no renewal note; not verified here | yes | `2d811f04582731bcd7c7a415b4d656f22a83baf4e467fc8d754f94760743dca5` |
| [72572](https://www.gutenberg.org/ebooks/72572) | Computers - the machines we think with, D. S. Halacy (1962) | PG clearance only: Gutenberg distributes it as US public domain, but the file has no renewal note; not verified here | yes | `35c9a1745c106938ce0364653f0c865945f5ee3e0745b75d32f5e49b5bd534f3` |
| [59316](https://www.gutenberg.org/ebooks/59316) | Computers on the Farm, USDA Farmers' Bulletin 2277 (1984) | US federal work (USDA Farmers' Bulletin): public domain in the US | no | `ee4c66e2741cc870dc405b442cb2e01c45defc37b43c9e565722e4d9e5438fee` |
| [14314](https://www.gutenberg.org/ebooks/14314) | Etiquette, Emily Post (1922) | published 1922 (before 1929): public domain in the US | yes | `e8a6668eafc4177158621a205c34f22db6d509508195aca74e65157a1911ccc3` |

Excluded: PG 101 The Hacker Crackdown (copyrighted, non-commercial); PG 118 Big Dummy's Guide (copyrighted). Mid-century titles are public domain in the US only; see audit 06 §A1 before sharing anything built from them.

## Leakage (G08-7)

Hard fail: any 8-gram (lowercased `[a-z0-9]+` words) shared between a non-task line and a validation or eval command. Offending lines were dropped before assembly (listed in `leakage_dropped.txt`), and the written files were re-checked: **0 leaking lines**.

Report only, 5-grams (`leakage_5gram.csv`):

| Corpus | Part | Held-out commands sharing a 5-gram | Lines | Top shared 5-grams |
|---|---|---|---|---|
| tokenizer_T1 | gutenberg_ab | 90 | 34 | know if you have any (34); and at the same time (32); by the end of the (8) |
| tokenizer_T1 | fineweb_edu | 47 | 18 | and at the same time (32); the end of the day (9); by the end of the (8) |
| tokenizer_T1 | modern_gutenberg | 42 | 8 | and at the same time (32); the end of the day (9); i ll see you there (1) |
| tokenizer_T1 | common_voice | 38 | 8 | and at the same time (32); due to unforeseen circumstances the (2); before the end of the (1) |
| tokenizer_T1 | massive | 630 | 140 | please send an email to (157); me the location of the (125); can you show me the (99) |
| tokenizer_T1 | sgd | 231 | 75 | me the location of the (125); let me know if you (52); me know if you have (34) |
| tokenizer_T1 | android_control | 128 | 27 | create a new contact for (46); a new contact for my (42); i need to add a (15) |
| C_pretrain | gutenberg_b_kept | 47 | 22 | and at the same time (32); the end of the day (9); to let you know that (3) |
| C_pretrain | modern_gutenberg | 46 | 23 | and at the same time (32); the end of the day (9); by the end of the (8) |
| C_pretrain | common_voice | 174 | 17 | can you show me the (99); and at the same time (32); if you have any questions (19) |
| C_pretrain | fineweb_edu | 68 | 32 | and at the same time (32); if you have any questions (19); the end of the day (9) |
| C_pretrain | ALL | 191 | 94 | can you show me the (99); and at the same time (32); if you have any questions (19) |

## NFKC (G08-5)

No Unicode normalization was applied. Characters NFKC would have changed (`nfkc_counts.csv`):

The old `corpus_A.txt`/`corpus_B.txt` were also built with `--ascii_quotes`: they contain no curly quotes, dashes or `…`. The new files keep them, which is most of the size difference to the old files.

| Source | Characters | Top |
|---|---|---|
| gutenberg_ab | 9 | U+2026 '…' x7, U+00BD '½' x1, U+03F0 'ϰ' x1 |
| modern_gutenberg | 4 | U+00BC '¼' x3, U+2026 '…' x1 |
| fineweb_edu | 645 | U+2026 '…' x397, U+2122 '™' x42, U+FE50 '﹐' x40, U+2033 '″' x26, U+2011 '‑' x21 |
| common_voice | 3 | U+2011 '‑' x2, U+2026 '…' x1 |
| massive | 0 |  |
| sgd | 0 |  |
| android_control | 182 | U+00A0 '\xa0' x154, U+00B4 '´' x28 |
