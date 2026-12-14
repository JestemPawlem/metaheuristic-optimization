#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "optimization_types.h"
#include "optimizers/optimizer.h"
#include "problems/optimization_problem.h"
#include "random.h"


template <std::size_t Dim>
class real_coded_genetic_algorithm : public optimizer<Dim>
{
public:
    struct parameters
    {
        std::size_t n_solutions{};
        float crossover_rate{};
        float mutation_rate{};
    };

    real_coded_genetic_algorithm(
        const optimization_problem<Dim>& problem,
        std::size_t max_evaluations,
        const parameters& parameters) :
        optimizer<Dim>(problem, max_evaluations),
        parameters_(parameters)
    {}

    metadata_list metadata() const noexcept override
    {
        return {
            { "algorithm", "rcga" },
            { "n_solutions", std::to_string(parameters_.n_solutions) },
            { "rcga_crossover_rate", std::to_string(parameters_.crossover_rate) },
            { "rcga_mutation_rate", std::to_string(parameters_.mutation_rate) }
        };
    }


protected:
    void run() override
    {
        const optimization_bounds<Dim>& bounds = this->bounds();
        const auto& [n_solutions, crossover_rate, mutation_rate] = parameters_;

        std::array<float, Dim> ranges{};
        for (std::size_t d{}; d < Dim; ++d)
            ranges[d] = bounds.upper[d] - bounds.lower[d];

        std::vector<solution> population(n_solutions * 2);

        for (std::size_t i{}; i < n_solutions; ++i)
        {
            for (std::size_t d{}; d < Dim; ++d)
                population[i].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);

            population[i].fitness = this->evaluate(population[i].parameters);
        }

        std::size_t iteration{};

        while (this->has_budget())
        {
            const float progress = this->progress();
            const float scale = 0.05f * std::pow(1.0f - progress, 2.0f) + 1e-5f;

            for (std::size_t i{}; i < n_solutions; i += 2)
            {
                std::size_t p1 = rng::index(n_solutions);
                std::size_t p2 = rng::index(n_solutions);
                const solution& parent1 = (population[p1].fitness < population[p2].fitness) ?
                    population[p1] : population[p2];

                std::size_t p3 = rng::index(n_solutions);
                std::size_t p4 = rng::index(n_solutions);
                const solution& parent2 = (population[p3].fitness < population[p4].fitness) ?
                    population[p3] : population[p4];

                solution offspring1, offspring2;

                if (rng::bernoulli(crossover_rate))
                {
                    for (std::size_t d{}; d < Dim; ++d)
                    {
                        float r = rng::uniform();
                        offspring1.parameters[d] = r * parent1.parameters[d] + (1.0f - r) * parent2.parameters[d];
                        offspring2.parameters[d] = (1.0f - r) * parent1.parameters[d] + r * parent2.parameters[d];
                    }
                }
                else
                {
                    offspring1.parameters = parent1.parameters;
                    offspring2.parameters = parent2.parameters;
                }

                for (std::size_t d{}; d < Dim; ++d)
                {
                    float sigma = ranges[d] * scale;

                    if (rng::bernoulli(mutation_rate))
                    {
                        offspring1.parameters[d] += rng::normal(0.0f, sigma);
                        offspring1.parameters[d] = std::clamp(offspring1.parameters[d], bounds.lower[d], bounds.upper[d]);
                    }
                    if (rng::bernoulli(mutation_rate))
                    {
                        offspring2.parameters[d] += rng::normal(0.0f, sigma);
                        offspring2.parameters[d] = std::clamp(offspring2.parameters[d], bounds.lower[d], bounds.upper[d]);
                    }
                }

                offspring1.fitness = this->evaluate(offspring1.parameters);
                population[n_solutions + i] = offspring1;

                if (i + 1 < n_solutions)
                {
                    offspring2.fitness = this->evaluate(offspring2.parameters);
                    population[n_solutions + i + 1] = offspring2;
                }
            }

            std::partial_sort(
                population.begin(),
                population.begin() + n_solutions,
                population.end(),
                [](const solution& a, const solution& b) {
                    return a.fitness < b.fitness;
                });

            this->report_iteration(++iteration);
        }
    }


private:
    const parameters parameters_;

    struct solution
    {
        std::array<float, Dim> parameters{};
        float fitness = std::numeric_limits<float>::max();
    };
};