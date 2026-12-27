import requests
import matplotlib.pyplot as plt
def download_file(url, path):
    response = requests.get(url)
    response.raise_for_status()  # Raises an error for bad status codes (like 404)

    with open(path, "wb") as file:
        file.write(response.content)





def plot(df, path):

    plt.figure(figsize=(8, 5))
    plt.plot(df.index, df['train'], marker='o', label='Train')
    plt.plot(df.index, df['valid'], marker='o', label='Valid')

    plt.title('Training vs. Validation Metric')
    plt.xlabel('Epoch')
    plt.ylabel('Metric Value')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f'{path}.png', dpi=300, bbox_inches='tight')

    plt.show()
