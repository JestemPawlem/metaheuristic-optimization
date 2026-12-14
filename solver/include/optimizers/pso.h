#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "optimization_types.h"
#include "optimizer.h"
#include "problems/optimization_problem.h"
#include "random.h"


template <std::size_t Dim>
class particle_swarm_optimization : public optimizer<Dim>
{
public:
    struct parameters
    {
        std::size_t n_solutions{};
        float inertia{};
        float c1{};
        float c2{};
    };

    particle_swarm_optimization(
        const optimization_problem<Dim>& problem,
        std::size_t max_evaluations,
        const parameters& parameters) :
        optimizer<Dim>(problem, max_evaluations),
        parameters_(parameters)
    {}

    metadata_list metadata() const noexcept override
    {
        return {
            { "algorithm", "pso" },
            { "n_solutions", std::to_string(parameters_.n_solutions) },
            { "pso_inertia", std::to_string(parameters_.inertia) },
            { "pso_c1", std::to_string(parameters_.c1) },
            { "pso_c2", std::to_string(parameters_.c2) }
        };
    }


protected:
    void run() override
    {
        const optimization_bounds<Dim>& bounds = this->bounds();
        const auto& [n_solutions, inertia, c1, c2] = parameters_;

        std::array<float, Dim> ranges{};
        std::array<float, Dim> max_step{};
        for (std::size_t d{}; d < Dim; ++d)
        {
            ranges[d] = bounds.upper[d] - bounds.lower[d];
            max_step[d] = ranges[d] * 0.1f;
        }

        std::vector<solution> solutions(n_solutions);

        for (std::size_t i{}; i < n_solutions; ++i)
        {
            for (std::size_t d{}; d < Dim; ++d)
            {
                solutions[i].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);
                solutions[i].step[d] = rng::uniform(-ranges[d] * 0.05f, ranges[d] * 0.05f);
                solutions[i].best_parameters[d] = solutions[i].parameters[d];
            }

            solutions[i].best_fitness = this->evaluate(solutions[i].parameters);
        }

        std::size_t iteration{};

        while (this->has_budget())
        {
            for (std::size_t s{}; s < n_solutions; ++s)
            {
                const auto& global_best = this->best_parameters();

                for (std::size_t d{}; d < Dim; ++d)
                {
                    float r1 = rng::uniform();
                    float r2 = rng::uniform();

                    solutions[s].step[d] = inertia * solutions[s].step[d] +
                        c1 * r1 * (solutions[s].best_parameters[d] - solutions[s].parameters[d]) +
                        c2 * r2 * (global_best[d] - solutions[s].parameters[d]);

                    solutions[s].step[d] = std::clamp(solutions[s].step[d], -max_step[d], max_step[d]);
                    solutions[s].parameters[d] += solutions[s].step[d];

                    if (solutions[s].parameters[d] < bounds.lower[d])
                    {
                        solutions[s].parameters[d] = bounds.lower[d];
                        solutions[s].step[d] = -solutions[s].step[d];
                    }
                    else if (solutions[s].parameters[d] > bounds.upper[d])
                    {
                        solutions[s].parameters[d] = bounds.upper[d];
                        solutions[s].step[d] = -solutions[s].step[d];
                    }
                }

                float fitness = this->evaluate(solutions[s].parameters);

                if (fitness < solutions[s].best_fitness)
                {
                    solutions[s].best_parameters = solutions[s].parameters;
                    solutions[s].best_fitness = fitness;
                }
            }

            this->report_iteration(++iteration);
        }
    }


private:
    const parameters parameters_;

    struct solution
    {
        std::array<float, Dim> parameters{};
        std::array<float, Dim> step{};
        std::array<float, Dim> best_parameters{};
        float best_fitness{};
    };
};