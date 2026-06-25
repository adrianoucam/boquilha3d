#
# parabolica de adolph sax
'''
A "parabólica de Adolphe Sax" refere-se ao formato específico que Adolphe Sax, o inventor do saxofone, utilizou no projeto do corpo interno do instrumento. Adolphe Sax foi um engenheiro belga que patenteou o saxofone em 1846. Ele experimentou diversos formatos de tubo para otimizar a resposta tonal e a afinação do instrumento, optando por uma curva parabólica interna em vez de um cone reto.

Características da Parabólica de Adolphe Sax:
Formato Parabólico:

Definição: Em vez de um cone reto simples, o tubo interno do saxofone apresenta uma curva suave que se assemelha a uma parábola. Isso significa que o diâmetro do tubo não aumenta linearmente de uma extremidade à outra, mas sim de uma forma mais gradual e suave.
Vantagem Acústica: Este formato ajuda a produzir um timbre mais rico e cheio, melhorando a projeção e a ressonância do instrumento. A transição suave nas dimensões do tubo contribui para uma resposta mais uniforme em toda a extensão do saxofone.
Projeção Sonora:

O design parabólico ajuda a focar e projetar o som de maneira mais eficiente, permitindo que o saxofone tenha um volume considerável sem perder qualidade tonal.
Afinação:

A curva parabólica também contribui para uma afinação mais precisa e estável em todas as notas, o que é essencial para a performance musical.
Harmônicos e Timbre:

O formato parabólico favorece a produção de harmônicos mais ricos, resultando em um som característico e distintivo do saxofone. A qualidade dos harmônicos é crucial para o timbre do instrumento, afetando sua cor e brilho.

'''
import random
import numpy as np
from deap import base, creator, tools, algorithms
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

SPEED_OF_SOUND = 34300  # Velocidade do som em cm/s

# Função de avaliação para o tudel
def evaluate(neck):
    # Descompactar os parâmetros do tudel
    length, a, b, inner_diameter_start, inner_diameter_end, freq_boquilha = neck

    # Placeholder para a avaliação da qualidade do tudel
    length_score = -abs(length - 23.0)  # Idealmente 24 cm
    start_diameter_score = -abs(inner_diameter_start - 1.4)  # Idealmente 1.5 cm
    end_diameter_score = -abs(inner_diameter_end - 1.8)  # Idealmente 1.8 cm
    
    # Considerar a frequência da boquilha
    target_freq = 430  # Frequência desejada em Hz
    freq_score = -abs((SPEED_OF_SOUND / (2 * length)) - target_freq)

    # Somar todos os scores para obter uma avaliação geral
    total_score = length_score + start_diameter_score + end_diameter_score + freq_score
    return total_score,

# Configurar o Algoritmo Genético com DEAP
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

# Parâmetros do tudel
toolbox.register("attr_length", random.uniform, 20.0, 28.0)  # Comprimento entre 20 cm e 28 cm
toolbox.register("attr_a", random.uniform, 0.0001, 0.001)  # Coeficiente a da parábola
toolbox.register("attr_b", random.uniform, -0.1, 0.1)  # Coeficiente b da parábola
toolbox.register("attr_inner_diameter_start", random.uniform, 1.2, 1.8)  # Diâmetro inicial entre 1.2 cm e 1.8 cm
toolbox.register("attr_inner_diameter_end", random.uniform, 1.5, 2.0)  # Diâmetro final entre 1.5 cm e 2.0 cm
toolbox.register("attr_freq_boquilha", random.uniform, 400, 500)  # Frequência da boquilha entre 400 Hz e 500 Hz

# Função para criar um indivíduo
toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_length, toolbox.attr_a, toolbox.attr_b,
                  toolbox.attr_inner_diameter_start, toolbox.attr_inner_diameter_end, toolbox.attr_freq_boquilha), n=1)

# Função para criar a população
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

# Operadores genéticos
toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("evaluate", evaluate)

# Função principal para executar o AG para otimização do tudel
def main():
    random.seed(64)

    pop = toolbox.population(n=100)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    logbook = tools.Logbook()
    logbook.header = ["gen", "nevals"] + stats.fields

    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=150, stats=stats,
                                   halloffame=hof, verbose=True)

    
    #for gen, entry in enumerate(log):
    #    logbook.record(gen=gen, nevals=entry['nevals'], **entry)
    for gen, entry in enumerate(log):
      logbook.record(**entry)

    return pop, logbook, hof

if __name__ == "__main__":
    print("Otimização do tudel do saxofone tenor...")
    pop, logbook, hof = main()
    best_ind = hof[0]
    print(f"Melhor tudel encontrado:")
    print(f"Comprimento={best_ind[0]:.2f} cm, Coeficiente a={best_ind[1]:.6f}, Coeficiente b={best_ind[2]:.4f}, Diâmetro inicial={best_ind[3]:.2f} cm, Diâmetro final={best_ind[4]:.2f} cm,")


    # Parâmetros do melhor tudel encontrado
    length = best_ind[0]
    a = best_ind[1]
    b = best_ind[2]
    inner_diameter_start = best_ind[3]
    inner_diameter_end = best_ind[4]
    freq_boquilha = 27.61 #best_ind[5]
    print(f"Frequência da boquilha={best_ind[5]:.2f} Hz")

    # Calcular a frequência gerada pelo tudel mais a boquilha
    fundamental_freq_tudel = SPEED_OF_SOUND / (2 * length)
    freq_gerada = fundamental_freq_tudel + freq_boquilha

    print(f"Frequência gerada pelo tudel mais a boquilha: {freq_gerada:.2f} Hz")

    # Calcular as posições dos harmônicos (nós e antinós) ao longo do tudel
    harmonics = [(fundamental_freq_tudel * n, n) for n in range(1, 9)]  # Primeiro a oitavo harmônico
    notes_freqs = {
        "C4": 261.63, "D4": 293.66, "E4": 329.63, "F4": 349.23, "G4": 392.00,
        "A4": 440.00, "B4": 493.88, "C5": 523.25
    }
    notes_positions = []
    for freq, n in harmonics:
        wavelength = SPEED_OF_SOUND / freq
        position = length * (1 - 1/(2*n))  # Posição dos nós para um tubo cônico
        closest_note = min(notes_freqs.items(), key=lambda x: abs(x[1] - freq))
        notes_positions.append((position, closest_note[0], freq))

    # Plotar o tudel e os pontos harmônicos
    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Gerar o perfil parabólico do cone
    z = np.linspace(0, length, 100)
    r = a * z**2 + b * z + inner_diameter_start
    theta = np.linspace(0, 2 * np.pi, 100)
    theta_grid, z_grid = np.meshgrid(theta, z)
    r_grid = np.tile(r, (100, 1)).T

    x_grid = r_grid * np.cos(theta_grid)
    y_grid = r_grid * np.sin(theta_grid)

    ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.6, cmap='viridis')

    # Adicionar as linhas verticais para os harmônicos
    for position, note, freq in notes_positions:
        ax.text(0, 0, position, f"{note}\n({freq:.2f} Hz)", color='r', ha='center')
        ax.plot([0, 0], [0, 0], [0, position], 'r--')
        ax.plot([0, r[int(position * len(r) / length)]], [0, 0], [position, position], 'r--')

    ax.set_xlabel("X (cm)")
    ax.set_ylabel("Y (cm)")
    ax.set_zlabel("Comprimento (cm)")
    ax.set_title("Perfil 3D do Tudel do Saxofone Tenor com Pontos Harmônicos")

    plt.show()

    # Plotar a evolução do fitness ao longo das gerações
    gen = logbook.select("gen")
    fit_maxs = logbook.select("max")
    fit_avgs = logbook.select("avg")

    plt.figure(figsize=(10, 6))
    plt.plot(gen, fit_maxs, label="Máximo Fitness")
    plt.plot(gen, fit_avgs, label="Fitness Médio")
    plt.xlabel("Geração")
    plt.ylabel("Fitness")
    plt.title("Evolução do Fitness ao Longo das Gerações")
    plt.legend()
    plt.grid(True)
    plt.show()


