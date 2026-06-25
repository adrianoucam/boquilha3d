import random
import numpy as np
from deap import base, creator, tools, algorithms
import matplotlib.pyplot as plt
import logbook 

# Função de avaliação para o tudel
def evaluate(neck):
    # Descompactar os parâmetros do tudel
    length, taper, inner_diameter_start, inner_diameter_end, hole_size = neck

    # Placeholder para a avaliação da qualidade do tudel
    # Este é um exemplo simplificado, a função real deveria
    # considerar testes acústicos reais e medições precisas
    length_score = -abs(length - 24.0)  # Idealmente 24 cm
    taper_score = -abs(taper - 0.02)  # Idealmente conicidade de 2%
    start_diameter_score = -abs(inner_diameter_start - 1.5)  # Idealmente 1.5 cm
    end_diameter_score = -abs(inner_diameter_end - 1.8)  # Idealmente 1.8 cm
    hole_size_score = -abs(hole_size - 0.5)  # Idealmente 0.5 cm

    # Somar todos os scores para obter uma avaliação geral
    total_score = length_score + taper_score + start_diameter_score + end_diameter_score + hole_size_score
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

toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.attr_length, toolbox.attr_taper, toolbox.attr_inner_diameter_start,
                  toolbox.attr_inner_diameter_end, toolbox.attr_hole_size), n=1)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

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

    for gen, entry in enumerate(log):
      logbook.record(**entry)

    #    logbook.record(gen=gen, nevals=entry['nevals'], **entry)
    #  logbook.record(nevals=entry['nevals'], **entry)
    # logbook.record(nevals=entry['nevals'], **entry)

    # print(pop, logbook, hof)
    return pop, logbook, hof

if __name__ == "__main__":
    print("Otimização do tudel do saxofone tenor...")
    pop, logbook, hof = main()
    
    best_ind = hof[0]
    print(f"Melhor tudel encontrado:")
    print(f"Comprimento={best_ind[0]:.2f} cm, Conicidade={best_ind[1]:.4f}, Diâmetro inicial={best_ind[2]:.2f} cm, Diâmetro final={best_ind[3]:.2f} cm, Tamanho do furo={best_ind[4]:.2f} cm")

    # Plotar os resultados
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
