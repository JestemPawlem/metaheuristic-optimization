#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include "optimization_types.h"
#include "optimizers/optimizer.h"
#include "problems/optimization_problem.h"
#include "random.h"


template <std::size_t Dim>
class ant_colony_optimization : public optimizer<Dim>
{
public:
    struct parameters
    {
        std::size_t n_solutions{};

        float locality{};
        float evaporation{};
    };

    ant_colony_optimization(
        const optimization_problem<Dim>& problem,
        std::size_t max_evaluations,
        const parameters& parameters) :
        optimizer<Dim>(problem, max_evaluations),
        parameters_(parameters)
    {}

    metadata_list metadata() const noexcept override
    {
        return {
            { "algorithm", "aco" },
            { "n_solutions", std::to_string(parameters_.n_solutions) },
            { "aco_locality", std::to_string(parameters_.locality) },
            { "aco_evaporation", std::to_string(parameters_.evaporation) }
        };
    }


protected:
    void run() override
    {
        const optimization_bounds<Dim>& bounds = this->bounds();
        const auto& [n_solutions, locality, evaporation] = parameters_;

        std::vector<solution> solutions(n_solutions);
        solutions.reserve(n_solutions * 2);

        for (std::size_t i{}; i < n_solutions; ++i)
        {
            for (std::size_t d{}; d < Dim; ++d)
                solutions[i].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);

            solutions[i].fitness = this->evaluate(solutions[i].parameters);
        }

        auto sort_solutions = [](std::vector<solution>& pop)
            {
                std::sort(pop.begin(), pop.end(),
                    [](const solution& a, const solution& b) {
                        return a.fitness < b.fitness;
                    });
            };

        sort_solutions(solutions);

        std::vector<float> weights(n_solutions);
        const float denom = locality * n_solutions * std::sqrt(2.0f * std::numbers::pi_v<float>);
        for (std::size_t p{}; p < n_solutions; ++p)
        {
            const float p_f = static_cast<float>(p);
            float exp_arg = -(p_f * p_f) / (2.0f * locality * locality * n_solutions * n_solutions);
            weights[p] = (1.0f / denom) * std::exp(exp_arg);
        }

        std::vector<solution> new_solutions(n_solutions);
        std::size_t iteration{};

        while (this->has_budget())
        {
            for (std::size_t s{}; s < n_solutions; ++s)
            {
                std::size_t l = rng::discrete(weights);

                for (std::size_t d{}; d < Dim; ++d)
                {
                    float sum_dist{};
                    for (std::size_t e{}; e < n_solutions; ++e)
                        sum_dist += std::abs(solutions[e].parameters[d] - solutions[l].parameters[d]);

                    float sigma = evaporation * (sum_dist / static_cast<float>(n_solutions - 1));
                    sigma = std::max(sigma, 1e-6f);

                    new_solutions[s].parameters[d] = std::clamp(rng::normal(solutions[l].parameters[d], sigma),
                        bounds.lower[d], bounds.upper[d]);
                }

                new_solutions[s].fitness = this->evaluate(new_solutions[s].parameters);
            }

            solutions.insert(solutions.end(), new_solutions.begin(), new_solutions.end());
            sort_solutions(solutions);
            solutions.resize(n_solutions);

            this->report_iteration(++iteration);
        }
    }


private:
    const parameters parameters_;

    struct solution
    {
        std::array<float, Dim> parameters{};
        float fitness{};
    };
};