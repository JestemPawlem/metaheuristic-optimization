#pragma once

#include <algorithm>
#include <array>
#include <cassert>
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
class grey_wolf_optimizer : public optimizer<Dim>
{
public:
    struct parameters
    {
        std::size_t n_solutions{};
    };

    grey_wolf_optimizer(
        const optimization_problem<Dim>& problem,
        std::size_t max_evaluations,
        const parameters& parameters) :
        optimizer<Dim>(problem, max_evaluations),
        parameters_(parameters)
    {}

    metadata_list metadata() const noexcept override
    {
        return {
            { "algorithm", "gwo" },
            { "n_solutions", std::to_string(parameters_.n_solutions) }
        };
    }


protected:
    void run() override
    {
        const optimization_bounds<Dim>& bounds = this->bounds();
        const std::size_t n_solutions = parameters_.n_solutions;

        assert(n_solutions >= 3);

        std::vector<solution> solutions(n_solutions);

        for (std::size_t i{}; i < n_solutions; ++i)
        {
            for (std::size_t d{}; d < Dim; ++d)
                solutions[i].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);

            solutions[i].fitness = this->evaluate(solutions[i].parameters);
        }

        solution alpha{};
        solution beta{};
        solution delta{};

        auto update_hierarchy = [&](const std::vector<solution>& pop)
            {
                alpha = {}; beta = {}; delta = {};

                for (const solution& s : pop)
                {
                    if (s.fitness < alpha.fitness)
                    {
                        delta = beta;
                        beta = alpha;
                        alpha = s;
                    }
                    else if (s.fitness < beta.fitness)
                    {
                        delta = beta;
                        beta = s;
                    }
                    else if (s.fitness < delta.fitness)
                    {
                        delta = s;
                    }
                }
            };

        update_hierarchy(solutions);

        std::size_t iteration{};

        while (this->has_budget())
        {
            const float a = 2.0f * std::pow(1.0f - this->progress(), 2.0f);

            for (std::size_t i{}; i < n_solutions; ++i)
            {
                std::array<float, Dim> new_parameters{};

                for (std::size_t d{}; d < Dim; ++d)
                {
                    float r1_a = rng::uniform(), r2_a = rng::uniform();
                    float A1 = a * (2.0f * r1_a - 1.0f);
                    float C1 = 2.0f * r2_a;
                    float D_alpha = std::abs(C1 * alpha.parameters[d] - solutions[i].parameters[d]);
                    float X1 = alpha.parameters[d] - A1 * D_alpha;

                    float r1_b = rng::uniform(), r2_b = rng::uniform();
                    float A2 = a * (2.0f * r1_b - 1.0f);
                    float C2 = 2.0f * r2_b;
                    float D_beta = std::abs(C2 * beta.parameters[d] - solutions[i].parameters[d]);
                    float X2 = beta.parameters[d] - A2 * D_beta;

                    float r1_d = rng::uniform(), r2_d = rng::uniform();
                    float A3 = a * (2.0f * r1_d - 1.0f);
                    float C3 = 2.0f * r2_d;
                    float D_delta = std::abs(C3 * delta.parameters[d] - solutions[i].parameters[d]);
                    float X3 = delta.parameters[d] - A3 * D_delta;

                    new_parameters[d] = std::clamp(
                        0.5f * X1 +  0.3f * X2 + 0.2f * X3,
                        bounds.lower[d],
                        bounds.upper[d]
                    );
                }

                const float fitness = this->evaluate(new_parameters);
                if (fitness < solutions[i].fitness)
                {
                    solutions[i].parameters = new_parameters;
                    solutions[i].fitness = fitness;
                }
            }

            update_hierarchy(solutions);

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