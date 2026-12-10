# this file should be able to run for a specified folder that is put in the folder this file exists in
# it will do the analysis and create the pdf output
# 1 pdf per file run where each page includes the details of each class (0 thorugh 6, 7 total)

import numpy as np
import scipy
from fpdf import FPDF
import matplotlib.pyplot as plt
from pathlib import Path


def image_diversity_per_class(images, labels, run_tag):
    pdf_output = FPDF()
    for class_num in range(0, 7):
        class_images = images[labels == class_num]
        class_images_lst = list(class_images)
        if len(class_images_lst) == 0:
            continue
        flattened_img_lst = [x.flatten() for x in class_images_lst]
        distances = scipy.spatial.distance.cdist(flattened_img_lst, flattened_img_lst, metric="euclidean")
        diag = np.eye(len(distances))
        np.fill_diagonal(diag, np.inf)
        img_distances = distances + diag # diagonals are 0 normally since img with itself dist is 0
        # for mins, each img has the smallest distance for any other timage
        # argmin has the index of the img that has the smallest dist
        mins = np.min(img_distances, axis=1)
        argmins = np.argmin(img_distances, axis=1)
        # min of all mins distances
        return_min_of_min_distance_val = round(min(mins), 3)
        return_max_of_min_distance_val = round(max(mins), 3)
        mins_index_display_smallestmindist, mins_index_display_largestmindist = np.argmin(mins), np.argmax(mins)
        # this has the index of the comparison we want to look at in mins where we need the index to fetch img A and then the argmins@this index to get img B
        
        pdf_output.add_page()
        pdf_output.set_font("Times")
        pdf_output.cell(text=f"Title: {run_tag},  Class: {class_num}")
        pdf_output.ln(10)
        pdf_output.cell(text=f"CLASS {class_num} pairwise: the min and max distances: {return_min_of_min_distance_val}, {return_max_of_min_distance_val}")
        pdf_output.ln(10)
        pdf_output.cell(text="Min of mins distance image comparison: ")
        pdf_output.ln(5)
        plt.imshow(class_images[mins_index_display_smallestmindist])
        plt.savefig(f"div_run_{run_tag}/{run_tag}_{class_num}_imgA.png")
        plt.imshow(class_images[argmins[mins_index_display_smallestmindist]])
        plt.savefig(f"div_run_{run_tag}/{run_tag}_{class_num}_imgB.png")
        pdf_output.image(f"div_run_{run_tag}/{run_tag}_{class_num}_imgA.png", w=50)
        pdf_output.image(f"div_run_{run_tag}/{run_tag}_{class_num}_imgB.png", w=50)
        pdf_output.ln(10)
        pdf_output.cell(text="Max of mins distance image comparison: ")
        pdf_output.ln(5)
        plt.imshow(class_images[mins_index_display_largestmindist])
        plt.savefig(f"div_run_{run_tag}/{run_tag}_{class_num}_imgC.png")
        plt.imshow(class_images[argmins[mins_index_display_largestmindist]])
        plt.savefig(f"div_run_{run_tag}/{run_tag}_{class_num}_imgD.png")
        pdf_output.image(f"div_run_{run_tag}/{run_tag}_{class_num}_imgC.png", w=50)
        pdf_output.image(f"div_run_{run_tag}/{run_tag}_{class_num}_imgD.png", w=50)
    pdf_output.output(f"{run_tag}_diversity.pdf")

def main(foldername):
    Path(f"div_run_{foldername}").mkdir(exist_ok=True)
    images = np.load(f"{foldername}/images.npy")
    labels = np.load(f"{foldername}/labels.npy")
    image_diversity_per_class(images, labels, foldername)

# main("linear_2k")
# main("compress01_2k")
# main("compress01_dz_2k")
# main("compress025_2k")
# main("compress025_dz_2k")
# main("compress05_2k")
# main("compress05_dz_2k")
# main("cosine_2k")
# main("gamma1.5_2k")
# main("gamma2.0_2k")
# main("gap_2k")
# main("sigmoid_2k")

main("compress01_8k")
main("compress01_gamma2.0_8k")
main("cosine_full")
main("gamma2.0_8k")
main("gap_8k")
main("linear")
main("sigmoid_8k")
main("minority_compress01_g1.0_for8k")
main("minority_compress01_g2.0_for8k")
main("minority_linear_g1.0_for8k")
main("minority_linear_g2.0_for8k")