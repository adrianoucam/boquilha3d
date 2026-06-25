import random
import numpy as np
from deap import base, creator, tools, algorithms
import matplotlib.pyplot as plt

# Função de avaliação para o tudel, levando em consideração a afinação em Hz
def evaluate_with_tuning(neck):
    length, taper, inner_diameter_start, inner_diameter_end, hole_size, tuning, boquilha_diameter, corpo_diameter = neck

    # Avaliação da qualidade do tudel
    length_score = -abs(length - 24.0)  # Idealmente 24 cm
    taper_score = -abs(taper - 0.02)  # Idealmente conicidade de 2%
    start_diameter_score = -abs(inner_diameter_start - 1.5)  # Idealmente 1.5 cm
    end_diameter_score = -abs(inner_diameter_end - 1.8)  # Idealmente 1.8 cm
    hole_size_score = -abs(hole_size - 0.5)  # Idealmente 0.5 cm

    # Avaliação da afinação em Hz
    tuning_score = -abs(tuning - 440)  # Idealmente 440 Hz

    # Somar os scores para obter uma avaliação geral
    total_score = length_score + taper_score + start_diameter_score + end_diameter_score + hole_size_score + tuning_score
    return total_score,

# Configurar o Algoritmo Genético com DEAP
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()

# Registrar os atributos do tudel
toolbox.register("attr_length", random.uniform, 20.0, 28.0)  # Comprimento entre 20 cm e 28 cm
toolbox.register("attr_taper", random.uniform, 0.01, 0.03)  # Conicidade entre 1% e 3%
toolbox.register("attr_inner_diameter_start", random.uniform, 1.2, 1.8)  # Diâmetro interno na ponta inicial entre 1.2 cm e 1.8 cm
toolbox.register("attr_inner_diameter_end", random.uniform, 1.5, 2.0)  # Diâmetro interno na ponta final entre 1.5 cm e 2.0 cm
toolbox.register("attr_hole_size", random.uniform, 0.3, 0.7)  # Tamanho do furo do registro entre 0.3 cm e 0.7 cm
toolbox.register("attr_tuning", random.uniform, 430, 450)  # Afinação entre 430 Hz e 450 Hz
toolbox.register("attr_boquilha_diameter", random.uniform, 1.2, 1.8)  # Diâmetro na ponta da boquilha
toolbox.register("attr_corpo_diameter", random.uniform, 5.0, 6.0)  # Diâmetro na ponta do corpo do instrumento

toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_length, toolbox.attr_taper, toolbox.attr_inner_diameter_start,
                  toolbox.attr_inner_diameter_end, toolbox.attr_hole_size, toolbox.attr_tuning,
                  toolbox.attr_boquilha_diameter, toolbox.attr_corpo_diameter), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

toolbox.register("mate", tools.cxBlend, alpha=0.5)
toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("evaluate", evaluate_with_tuning)

# Função para sugerir ajustes com base nas medidas do tudel e na afinação desejada
def suggest_adjustments(best_ind):
    # Lógica para sugerir ajustes com base nas medidas do tudel e na afinação desejada
    pass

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

    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=150, stats=stats,
                                   halloffame=hof, verbose=True)

    return pop, log, hof

if __name__ == "__main__":
    print("Otimização do tudel do saxofone tenor...")
    pop, log, hof = main()
    
    best_ind = hof[0]
    print(f"Melhor tudel encontrado:")
    print(f"Comprimento={best_ind[0]:.2f} cm, Conicidade={best_ind[1]:.4f}, Diâmetro inicial={best_ind[2]:.2f} cm, Diâmetro final={best_ind[3]:.2f} cm, Tamanho do furo={best_ind[4]:.2f} cm, Afinação={best_ind[5]:.2f} Hz, Diâmetro na boquilha={best_ind[6]:.2f} cm, Diâmetro no corpo={best_ind[7]:.2f} cm")

    # Calcular o volume do tudel
    radius = best_ind[3] / 2  # Raio é metade do diâmetro final
    height = best_ind[0]  # Altura é o comprimento do tudel
    volume = np.pi * (radius ** 2) * height

    print(f"Volume do tudel: {volume:.2f} cm³")

    # Plotar os resultados
    gen = log.select("gen")
    fit_maxs = log.select("max")
    fit_avgs = log.select("avg")

    plt.figure(figsize=(10, 6))
    plt.plot(gen, fit_maxs, label="Máximo Fitness")
    plt.plot(gen, fit_avgs, label="Fitness Médio")
    plt.xlabel("Geração")
    plt.ylabel("Fitness")
    plt.title("Evolução do Fitness ao Longo das Gerações")
    plt.legend()
    plt.grid(True)
    plt.show()

