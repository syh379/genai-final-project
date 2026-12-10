# Img diversity - Nandini Agarwal


This code looks at image diversity for each class in the DDPM generated samples, taking a look per class. It computes the euclidean distance between the sampled images. For each image, it finds its closest neighbor by distance. It finds and focuses on the pairs that had the lowest closest distance and the highest closest distance. It saves the quantitative distance results and qualitative image results for these two pairs for each class in a pdf file (each class is its own page), and the visualization helps the reader to see the varying ends of diversity in the specified samples for each class.
