| step | change | what limited the previous version | source | total correct | delta correct | precision | delta precision |
|---|---|---|---|---|---|---|---|
| 0 | lecture descriptor |  | Lec. 6 | 3566 |  | 0.7093 |  |
| 1 | scale-proportional window | 1.5x / 3x fail: window in octave pixels, not in units of the key-point scale | Lowe 2004 §6.1 | 4582 | 1016 | 0.8427 | 0.1335 |
| 2 | bilinear sampling | turned, scaled grid samples fall between pixels | Lec. 7 (bilinear) | 4609 | 27 | 0.8459 | 0.0032 |
| 3 | sub-pixel/scale localisation | positions on a 2^o-pixel grid miss the 2 px tolerance | Lowe §4; Brown & Lowe 2002 | 3966 | -643 | 0.8972 | 0.0513 |
| 4 | parabolic orientation peak | 15 deg worse than 30/90 deg: orientation quantised to 10-deg bins | Lowe §5 | 4339 | 373 | 0.9136 | 0.0163 |
| 5 | smoothed orientation histogram | noisy histograms: the peak jumps between bins | VLFeat; OpenCV SIFT | 4608 | 269 | 0.9233 | 0.0097 |
| 6 | Gaussian circular orientation window | square window sees other content after rotation | Lowe §5 | 4946 | 338 | 0.9326 | 0.0093 |
| 7 | Gaussian descriptor weighting | gradients at the window edge move in and out | Lowe §6.1 | 4923 | -23 | 0.9239 | -0.0087 |
| 8 | trilinear soft binning | gradients near a cell / bin border flip bins | Lowe §6.1 | 5070 | 147 | 0.9322 | 0.0083 |
| 9 | multiple orientations | two similar peaks: each image picks another | Lowe §5 (80 % rule) | 6065 | 995 | 0.936 | 0.0038 |
| 10 | edge-response rejection | DoG fires on edges, position along the edge undefined | Lowe §4.1 | 5128 | -937 | 0.9378 | 0.0018 |
| 11 | clipping at 0.2 | a few strong gradients dominate the vector | Lowe §6.1 | 5134 | 6 | 0.9476 | 0.0098 |
| 12 | RootSIFT | Euclidean distance dominated by the largest bins | Arandjelović & Zisserman 2012 | 5146 | 12 | 0.9649 | 0.0173 |
| 13 | doubling the input image | 3x copy: few key-points, the finest scales are lost | Lowe §3.3 | 20102 | 14956 | 0.9693 | 0.0044 |
