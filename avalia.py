import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

def evaluate_spectrum(wav_file):
    # Ler o arquivo de áudio
    sample_rate, data = wavfile.read(wav_file)

    # Se o áudio tiver dois canais (estéreo), converta para mono
    if len(data.shape) > 1:
        data = np.mean(data, axis=1)

    # Calcular a FFT
    n = len(data)
    fft_result = np.fft.fft(data)
    fft_magnitude = np.abs(fft_result)
    freq = np.fft.fftfreq(n, d=1/sample_rate)

    # Filtrar apenas a metade positiva do espectro
    positive_freq_indices = np.where(freq >= 0)
    freq = freq[positive_freq_indices]
    fft_magnitude = fft_magnitude[positive_freq_indices]

    # Normalizar a magnitude da FFT
    fft_magnitude = fft_magnitude / np.max(fft_magnitude)

    # Plotar o espectro
    plt.figure(figsize=(10, 6))
    plt.plot(freq, fft_magnitude)
    plt.title('Espectro de Frequência')
    plt.xlabel('Frequência (Hz)')
    plt.ylabel('Magnitude Normalizada')
    plt.grid()
    plt.show()

    # Retornar os resultados da FFT para análise adicional, se necessário
    return freq, fft_magnitude

if __name__ == "__main__":
    # Caminho para o arquivo de áudio WAV
    wav_file = 'path_to_your_test_sound.wav'
    
    # Avaliar o espectro do som
    freq, fft_magnitude = evaluate_spectrum(wav_file)
