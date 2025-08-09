import torch
import matplotlib.pyplot as plt

def show_results(noisy, clean, denoised, n=5):
    noisy = noisy.cpu().detach()
    clean = clean.cpu().detach()
    denoised = torch.sigmoid(denoised).cpu().detach()
    fig, axs = plt.subplots(n, 3, figsize=(9, 3*n))
    for i in range(n):
        axs[i, 0].imshow(noisy[i][0], cmap='gray')
        axs[i, 0].set_title('Noisy')
        axs[i, 1].imshow(clean[i][0], cmap='gray')
        axs[i, 1].set_title('Clean')
        axs[i, 2].imshow(denoised[i][0], cmap='gray')
        axs[i, 2].set_title('Denoised')
        for ax in axs[i]:
            ax.axis('off')
    plt.tight_layout()
    plt.show()
