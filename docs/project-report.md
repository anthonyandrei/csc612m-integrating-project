# SIMD and multicore acceleration for movie recommendations

CSC612M (Advanced Computer Architecture), De La Salle University, 1st Term SY 2026-2027

## Project overview

The program recommends movies by ranking their plot embeddings by cosine similarity to a query movie. An offline Python pipeline encodes plots from the CMU Movie Summary Corpus with `all-MiniLM-L6-v2` and writes 384-dimensional vectors to an MVE1 binary. The C search program loads that file and returns the top K matches, excluding the query movie itself.

The project measures how much SIMD and multicore execution reduce the latency of an exhaustive search and checks whether the optimized modes preserve the reference ranking for the tested query.

| Mode | Scoring | Workers | Result selection |
|---|---|---:|---|
| Scalar | Scalar C dot product | 1 | Sort all candidate scores |
| SIMD | AVX2 dot product | 1 | Sort all candidate scores |
| Multicore | AVX2 dot product over disjoint candidate ranges | Configurable with OpenMP | Keep the best K per worker in a bounded heap, then merge |

The single-thread SIMD mode also uses AVX2 for normalization. Each AVX2 iteration handles eight float32 values, with a scalar loop for any remaining components. The multicore comparison combines parallel scoring with a change in result selection.

## Dataset

The CMU Movie Summary Corpus provides plot summaries in `plot_summaries.txt` and movie metadata in `movie.metadata.tsv`. The preparation script joins the two files by Wikipedia movie ID and takes the title from the metadata. Of the 42,306 plot rows, 42,207 had matching metadata and were included in the benchmark corpus. The remaining 99 had no metadata match. See the [generation manifest](../data/reports/manifest.json).

The Python script uses the pretrained Sentence Transformers model `all-MiniLM-L6-v2` to turn each plot summary into a 384-component float32 vector. For plots longer than 254 tokens, the script encodes chunks separately and averages their vectors component by component. The resulting `data/full_movies.bin` stores the movie IDs, titles, and embeddings.

### Example movie record

The benchmark query, Wikipedia movie ID `30007`, is *The Matrix* (1999). Its raw entry in `plot_summaries.txt` is one tab-separated row. The plot summary contains 700 whitespace-separated words.

<details>
<summary>Full source row</summary>

```text
30007	 Computer programmer Thomas Anderson  is secretly a hacker known as "Neo". He is restless, eager and driven to learn the meaning of cryptic references to the "Matrix" appearing on his computer. A female hacker named Trinity  confirms that a man named Morpheus  can help him; however, three Agents, led by Agent Smith , arrest Neo and attempt to prevent him from collaborating with Morpheus. Undeterred, Neo meets with Morpheus and agrees to follow him by swallowing an offered red pill. Neo abruptly awakens in a liquid-filled vessel, connected along with millions of other people to an elaborate electrical structure. He is rescued by Morpheus and brought aboard a levitating ship called the Nebuchadnezzar. Morpheus tells Neo that humans are fighting against intelligent machines that were created early in the 21st century and have since taken control of the Earth's surface. The machines harvest the bioelectrical energy of humans, who are kept docile within the "Matrix" – a simulation of the world as it was in 1999. Neo has lived in this simulated world since birth; in reality, the year is closer to 2199. Morpheus and his crew belong to a group of free humans who "unplug" others from the Matrix and recruit them to their rebellion against the Machines. They are able to connect themselves to the Matrix and enter the simulated reality, where they can gain superhuman abilities by using their understanding of its true nature to manipulate its physical laws. Neo undergoes combat training to become a member of the rebellion. He is warned that fatal injuries within the Matrix will also kill one's physical body, and that the Agents he previously met are powerful sentient computer programs that eliminate human threats to the system. Morpheus believes that Neo is "the One", a man prophesied to end the war. The group enters the Matrix to visit the Oracle , who predicted the emergence of the One. The Oracle implies that Neo is not the One, but warns that Neo must soon choose between his life and that of Morpheus. As the group prepares to exit the Matrix, they are ambushed by Agents and tactical police, leading to the death of crew member Mouse . Morpheus allows himself to be captured to let Neo and the crew escape. As the rest of the crew heads to another telephone to leave the Matrix, they learn that their fellow crew member Cypher  has betrayed them. Disillusioned with the real world, Cypher had earlier made a deal with the Agents for a permanent return to the comfortable life of the Matrix, in exchange for handing over Morpheus to the Agents. Aboard the Nebuchadnezzar, Cypher murders crew members Switch, Apoc and Dozer before he is killed by Dozer's younger brother Tank . In the Matrix, the Agents drug and interrogate Morpheus in an attempt to learn his access codes to the mainframe computer in Zion, the humans' subterranean refuge in the real world. Neo and Trinity return to the Matrix and rescue Morpheus; in the process, Neo becomes more confident in his ability to manipulate the Matrix, and is ultimately able to dodge bullets fired at him. Morpheus and Trinity use a telephone to exit the Matrix, but Neo is ambushed by Agent Smith before he can leave. He stands his ground and defeats Smith, but is forced to flee when the Agent comes back in another body. In the real world, "sentinel" machines converge on the Nebuchadnezzar. In the Matrix, just before reaching another exit, Neo is shot and killed by Agent Smith. Trinity, who is standing over Neo's body in the real world, whispers that the Oracle told her she would fall in love with the One. She kisses Neo and restores his life. In the Matrix, Neo revives with new power to perceive and control the simulated world, and effortlessly destroys Agent Smith, before returning to the real world in time for the ship's EMP weapon to destroy the attacking sentinels. The film ends with Neo back in the Matrix, making a telephone call promising that he will demonstrate to the people imprisoned in the Matrix that "anything is possible." He hangs up the phone and flies into the sky.
```

</details>

The full embedding comes from `data/full_movies.bin`. The decimal values reproduce the stored float32 values when read back as float32.

<details>
<summary>Full embedding (384 values)</summary>

```text
[
  -0.0707824081, 0.030553991, -0.104778707, 0.0186189767, 0.00818846375, -0.0516539812, 0.0422830097, -0.0423672609,
  0.019912092, 0.0367234871, -0.0135206021, 0.0315184034, 0.0504910015, 0.0167681258, -0.021620702, 0.0138738854,
  0.0132635804, -0.0175136514, -0.0160755254, 0.0777977481, -0.0184523463, -0.0481635556, 0.0151644787, -0.019319335,
  -0.0470839515, 0.0519258343, 0.0365999937, -0.017779503, -0.0489966869, 0.00169975811, -0.0262169689, 0.0336294323,
  -0.0246096887, 0.0103680249, -0.0542654209, 0.0919307396, 0.0597805269, 0.0191206336, -0.0430689231, 0.0551725775,
  0.00765053835, -0.0142178871, -0.0686863884, 0.0442131236, 0.0259449054, -0.0501522943, -0.0516462289, -0.10359595,
  0.0534150526, -0.0102094021, -0.130440056, -0.00152305374, 0.0152213164, 0.0257588699, -0.00665937923, -0.0477596149,
  0.0577520207, -0.00472632051, -0.0100596836, -0.0546770804, 0.0400993526, -0.0542458892, -0.0175011307, 0.0178734064,
  0.0738840252, 0.00510410313, -0.0232011136, -0.021816453, -0.0422215983, 0.0268797055, -0.0663247555, -0.0228237193,
  -0.0680094361, -0.050166972, -0.0486802608, -0.00650931709, 0.0699190199, -0.0693160221, 0.0593633316, 0.0596696697,
  0.0925243795, -0.00154746976, -0.086784482, 0.0482256487, -0.03858402, 0.0888573974, -0.0278737023, 0.0619596317,
  0.0335273519, -0.00871290173, -0.0326802656, -0.0142902322, -0.00616377033, 0.0175605454, -0.0135081057, -0.00462250505,
  0.00819809362, 0.0419012196, -0.015578785, 0.0277595669, 0.0492647514, -0.0332936272, -0.0212808177, 0.0271402411,
  -0.0310508721, 0.013383165, 0.0409844071, -0.00445073098, -0.0137364548, 0.0198794659, -0.043429587, -0.0122653088,
  -0.00369510613, -0.00174183422, 0.0157528166, 0.104523741, -0.0167652331, 0.101154141, 0.0247267373, 0.0309453439,
  0.0645582825, 0.0197566096, 0.0554971918, 0.0894088, 0.0753723234, 0.0213992186, -0.0600324757, 1.03803535e-33,
  -0.0433742702, -0.00319814123, 0.0629822761, 0.0636564791, 0.0246202387, 0.0404542312, -0.0321910903, 0.00150262797,
  -0.00334973191, 0.00171741424, -0.0438246243, 0.0178293847, 0.0490911715, 0.0679161698, -0.0708550662, 0.00628923718,
  0.0062616514, -0.0552526265, -0.093194589, -0.0583406165, 0.0337250195, 0.0314697921, -0.0474317074, -0.000255750492,
  -0.00457699317, -0.0159187019, -0.0444391929, 0.0207727943, 0.0206725262, -0.0155956298, -0.0793774948, 0.104655981,
  -0.0466440581, 0.0480457246, -0.0116124433, 0.0332219824, -8.36290419e-05, -0.0188537203, -0.00402397942, -0.0841108561,
  -0.0535054617, 0.0696523786, 0.0327067226, -0.0171530508, -0.0303341672, -0.0533535108, 0.00440618675, 0.000932189636,
  -0.0365166441, -0.0303094815, 0.0124208638, 0.0244648885, -0.0261723101, 0.00397189707, -0.050409019, -0.000626609661,
  0.0124012511, 0.0204358026, -0.0231766663, 0.0824567676, 0.0686898679, -0.0370961949, 0.00286937691, 0.0780395642,
  -0.00235451106, -0.00523419911, -0.0372127816, 0.0133372331, 0.000129247783, 0.108463913, -0.0304269101, 0.0289990753,
  0.0364954025, -0.00760929519, -0.0260786731, -0.0272108056, 0.00598167256, -0.0382066704, -0.0837702826, 0.0117058251,
  -0.00179485278, -0.0508020222, -0.037598975, 0.00641622255, -0.0448107012, -0.00719322404, -0.0152146146, -0.0891165137,
  0.00612485688, 0.0312032793, 0.013985699, -0.075549148, -0.00253675901, 0.00227926858, -0.0711110309, -3.53544473e-33,
  -0.0134159084, -0.0313021541, -0.0563629046, -0.0327426344, 0.0350386128, -0.0567867495, -0.0195545908, -0.012744653,
  -0.0353808925, -0.00372513919, -0.00177206052, 0.00241464819, 0.04721177, 0.0563156828, 0.073084347, -0.0474693291,
  0.0224674232, -0.0453751683, -0.0301699769, 0.0129537545, -0.000764224445, 0.0258736163, -0.0714320317, -0.00899636187,
  0.0503948741, 0.00819173735, 0.0442519486, 0.0578955822, -0.0242564455, 0.00581337418, -0.0728320181, -0.0680946261,
  -0.056297902, 0.0461044051, 0.0520388074, 0.117431402, -0.024017565, -0.0461548902, 0.00505466294, -0.0173885245,
  -0.0188013148, -0.00748671219, -0.0856678039, 0.0364956968, 0.0109171737, 0.0504106916, -0.0100510158, 0.0595669225,
  -0.0111092143, -0.0291154124, 0.008169448, 0.039587196, -0.0229395237, 0.0232958645, -0.0114047239, -0.0198233984,
  -0.0033283988, 0.0310897287, 0.0723443329, -0.00764305238, 0.0195435286, -0.00413217582, -0.0272118933, -0.00775904395,
  -0.0127731031, -0.0201844536, -0.0402563959, 0.0546271726, -0.0238852054, 0.0311225764, 0.0540088266, 0.0412923768,
  -0.0731076896, -0.00663909502, 0.0311351791, 0.00840937719, -0.118601613, -0.0672567487, -0.0795076489, -0.0255564731,
  0.0081914505, -0.0467310771, 0.0647174269, 0.077492252, -0.00444179587, 0.0497801118, 0.0471684672, 0.00978979468,
  -0.0779143721, -0.0621962994, 0.0241807625, -0.0409519561, -0.0298578441, 0.0974044651, -0.108252779, -5.44280638e-08,
  -0.0253433362, -0.0152859353, 0.0406560823, -0.0802205503, 0.029999027, 1.3474375e-05, 0.0451367684, -0.0321576409,
  -0.000321750529, 0.0899555236, 0.0173373297, -0.041790776, 0.0525279753, 0.0343425162, 0.0406985283, 0.0769567192,
  -0.0219463352, -0.0348030366, -0.0154013261, -0.0351213031, -0.00894939527, -0.00622976013, -0.0408010781, 0.0503513739,
  -0.00901555922, 0.0137179932, -0.0212424695, 0.048509106, 0.0557709821, 0.033948414, -0.0549453087, -0.06262061,
  0.0656679347, 0.0284168106, -0.0516787842, 0.0408414826, 0.0222814996, 0.0153545104, 0.0408522598, -0.0280422606,
  -0.00313390698, 0.0211798251, -0.0273907967, 0.0150757143, -0.000581626082, -0.0234206785, -0.0472487994, -0.140958354,
  0.0491191521, -0.0250622444, 0.0642014742, 0.00444440544, -0.0157585964, 0.0598250069, 0.041584447, -0.0770859495,
  -0.0796873197, 0.0405748747, 0.0176210236, 0.0737802759, 0.0091643054, 0.0393917188, 0.00289664231, -0.053893894
]
```

</details>

### From query ID to recommendations

1. Given `30007` and `K=10`, the C program looks up the stored vector for *The Matrix*. It normalizes the candidate vectors before the timed queries and normalizes the query vector during each timed run.
2. The program skips the query movie and scores all 42,206 other movies. After the vectors are scaled to unit length, their dot product equals their cosine similarity. A score closer to 1 means the two plot vectors point in more similar directions.
3. The program returns the ten highest-scoring movies. In the four-worker run, *The Matrix Reloaded* ranked first with a score of `0.843974292`. See the [example recommendation output](#example-recommendation-output).

## Benchmark method

- **Hardware and build.** AMD Ryzen 9 5950X (16 cores, 32 logical processors) on Windows, using the `Release | x64` build and the `v143` project toolset. The matching debug symbols identify MSVC `19.44.35207.1`.
- **Run count.** Each reported query time is the median of 30 measured runs after one warmup.
- **Query timer.** Timing includes query normalization, scoring, and result selection. Multicore timing also includes worker coordination and the final merge.
- **Separate work.** Candidate normalization is timed separately. File loading, verification, and result printing take place outside the query timer.

The full-corpus benchmark uses movie ID `30007` with `K=10`. For the synthetic benchmark, the generator draws unnormalized float32 vector components from a standard normal distribution. It derives a seed from the base seed `6122026`, the candidate count, and the vector dimension. Each synthetic corpus has one query vector (ID `1`) plus the requested number of candidate vectors.

The candidate-count sweep varies how many vectors the program scores. The dimension sweep varies the work per comparison and includes 385 components to exercise the scalar remainder of the AVX2 loop. The K sweep varies how many results the program keeps, and the worker-count sweep measures scaling within the multicore implementation. The four sweeps cover 24 unique configurations and share a reference workload.

## Full-corpus results

![Horizontal bar chart of median full-corpus query time for scalar, SIMD, and four-worker multicore.](benchmark/figures/full-corpus-query-time.png)

| Mode | Workers used | Candidate normalization (ms) | Median query time (ms) | Query speedup vs. scalar |
|---|---:|---:|---:|---:|
| Scalar | 1 | 34.831 | 15.099 | 1.00× |
| SIMD | 1 | 29.107 | 9.014 | 1.68× |
| Multicore | 4 | 17.516 | 2.906 | 5.20× |

Four-worker multicore search took about one third of the single-thread SIMD query time. Its advantage includes both parallel scoring and bounded top-K selection, so this comparison combines two implementation changes. The worker sweep below compares thread counts within the same multicore implementation.

An independent Python calculation recomputed cosine similarity in double precision for every candidate. All three modes returned the same top 10 movie IDs in the same order as the reference. The largest absolute score differences were `3.034e-7` for scalar and `7.079e-8` for both SIMD and multicore, within the `1e-5` tolerance used for the check.

Full logs: [scalar](benchmark/scalar.md), [SIMD](benchmark/simd.md), and [multicore](benchmark/multicore.md).

### Example recommendation output

For *The Matrix* (ID `30007`) with `K=10`, the four-worker multicore run returned these first three matches.

| Rank | Movie ID | Title | Cosine similarity |
|---:|---:|---|---:|
| 1 | 123417 | The Matrix Reloaded | 0.843974292 |
| 2 | 210998 | The Matrix Revolutions | 0.804281592 |
| 3 | 180606 | The Animatrix | 0.758663177 |

## Synthetic results

All times below are median query times in milliseconds. Scalar and SIMD used one thread. Multicore used four threads except in the worker-count sweep. The tables use the saved [CSV](benchmark/synthetic/synthetic_results.csv) and [JSON](benchmark/synthetic/synthetic_results.json) exports.

### Candidate count

Vector dimension was 384 and `K=10`.

| Candidates | Scalar (ms) | SIMD (ms) | Multicore (ms) |
|---:|---:|---:|---:|
| 1,000 | 0.2873 | 0.0900 | 0.0565 |
| 10,000 | 3.2519 | 1.3624 | 0.3087 |
| 40,000 | 13.6696 | 7.2758 | 2.6656 |

Query time rose with candidate count in every mode. Four-worker multicore was fastest at all three sizes.

### Vector dimension

Candidate count was 40,000 and `K=10`.

| Dimension | Scalar (ms) | SIMD (ms) | Multicore (ms) |
|---:|---:|---:|---:|
| 128 | 7.1655 | 5.3415 | 0.8618 |
| 384 | 13.6696 | 7.2758 | 2.6656 |
| 385 | 13.6697 | 7.4694 | 2.3821 |

All three modes were fastest at dimension 128. Dimension 385 exercises the SIMD tail with one leftover component. These runs use different datasets for each dimension, so the difference between 384 and 385 does not isolate the cost of that component.

### Result count

Candidate count was 40,000 and vector dimension was 384.

| K | Scalar (ms) | SIMD (ms) | Multicore (ms) |
|---:|---:|---:|---:|
| 1 | 13.6448 | 8.0267 | 2.4182 |
| 10 | 13.6696 | 7.2758 | 2.6656 |
| 100 | 13.6631 | 7.6694 | 2.4722 |

Scalar stayed within about 0.03 ms across the three values of K. SIMD and multicore times varied without a consistent trend as K increased. Every mode still scored the full candidate set.

### Worker count

Candidate count was 40,000, vector dimension was 384, and `K=10`. The requested worker count matched the number of threads used in each run.

![Line chart of multicore query time with 1, 2, 4, and 8 workers. The time rises slightly from two to four workers.](benchmark/figures/query-time-by-worker-count.png)

| Workers | Multicore query time (ms) | Speedup vs. one worker |
|---:|---:|---:|
| 1 | 4.2223 | 1.00× |
| 2 | 2.5210 | 1.67× |
| 4 | 2.6656 | 1.58× |
| 8 | 1.8472 | 2.29× |

Eight workers gave the lowest measured query time. Two workers were slightly faster than four in this sweep, so the measured gains did not increase at every step. The timings give the median within each configuration and do not quantify variation across independent benchmark sessions.

## Reproducing the measurements

From the repository root in PowerShell, build `Project1` in `Release | x64` and run the executable with the same corpus and query. The [repository README](../README.md) describes how to prepare the corpus.

```powershell
.\x64\Release\Project1.exe data\full_movies.bin 30007 10 scalar
.\x64\Release\Project1.exe data\full_movies.bin 30007 10 simd
.\x64\Release\Project1.exe data\full_movies.bin 30007 10 multicore 4
python scripts\run_synthetic_benchmarks.py --binary x64\Release\Project1.exe --modes scalar simd --multicore-mode multicore --report-dir docs\benchmark\synthetic
```

## Conclusion

On the full corpus, replacing the scalar kernels with AVX2 reduced median query time from 15.10 ms to 9.01 ms. Adding OpenMP workers and bounded top-K selection brought it to 2.91 ms with four workers and preserved the reference top 10 for the tested query. These measurements cover search latency on precomputed embeddings. They do not measure the time to encode plots or whether users find the recommendations relevant.

## Lessons and unfinished evaluation

The full-corpus comparison showed why the choice of top-K algorithm matters when interpreting parallel speedup. Multicore search changed both the scoring schedule and the selection algorithm, so the worker-count sweep gives a more direct comparison of thread scaling. The four-worker run was slightly slower than the two-worker run in that sweep, which makes it worth measuring worker counts on the machine used for the demo.

A parallel scalar baseline would use the same OpenMP worker ranges, per-worker heaps, and final merge as multicore AVX2, with scalar C kernels for normalization and scoring. Comparing the two at the same worker counts would measure the effect of SIMD within the parallel implementation. The benchmark would report candidate normalization separately from query time, as in the existing runs.
