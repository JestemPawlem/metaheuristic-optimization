#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <string>
#include <vector>

#include "optimization_types.h"
#include "optimizer.h"
#include "problems/optimization_problem.h"
#include "random.h"


template <std::size_t Dim>
class group_teaching_optimization_algorithm : public optimizer<Dim>
{
public:
	struct parameters
	{
		std::size_t n_solutions{};
	};

	group_teaching_optimization_algorithm(
		const optimization_problem<Dim>& problem,
		std::size_t max_evaluations,
		const parameters& parameters) :
		optimizer<Dim>(problem, max_evaluations),
		parameters_(parameters)
	{}

	metadata_list metadata() const noexcept override
	{
		return {
			{ "algorithm", "gtoa" },
			{ "n_solutions", std::to_string(parameters_.n_solutions) }
		};
	}

protected:
	void run() override
	{
		const optimization_bounds<Dim>& bounds = this->bounds();
		const std::size_t n_solutions = parameters_.n_solutions;

		assert(n_solutions >= 4);

		std::vector<solution> solutions(n_solutions);

		for (std::size_t s{}; s < n_solutions; ++s)
		{
			for (std::size_t d{}; d < Dim; ++d)
				solutions[s].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);

			solutions[s].fitness = this->evaluate(solutions[s].parameters);
		}

		const std::size_t half_size = n_solutions / 2;
		std::size_t iteration{};

		while (this->has_budget())
		{
			std::sort(solutions.begin(), solutions.end(),
				[](const solution& a, const solution& b) {
					return a.fitness < b.fitness;
				});
			const std::vector<solution> old_solutions = solutions;

			std::array<float, Dim> mean3{};
			for (std::size_t d{}; d < Dim; ++d)
			{
				mean3[d] = (
					solutions[0].parameters[d] +
					solutions[1].parameters[d] +
					solutions[2].parameters[d]) / 3.0f;
			}
			const float mean3_fitness = this->evaluate(mean3);

			const auto teacher = (solutions[0].fitness <= mean3_fitness)
				? solutions[0].parameters
				: mean3;

			std::array<float, Dim> class_mean{};
			for (std::size_t s{}; s < n_solutions; ++s)
			{
				for (std::size_t d{}; d < Dim; ++d)
					class_mean[d] += solutions[s].parameters[d];
			}
			for (std::size_t d{}; d < Dim; ++d)
				class_mean[d] /= static_cast<float>(n_solutions);

			for (std::size_t s{}; s < n_solutions; ++s)
			{
				solution candidate{};

				if (s < half_size)
				{
					const float f = static_cast<float>(rng::index(2) + 1);
					for (std::size_t d{}; d < Dim; ++d)
					{
						const float r1 = rng::uniform();
						const float r2 = rng::uniform();

						candidate.parameters[d] = solutions[s].parameters[d] +
							r1 * (teacher[d] - f * (r2 * class_mean[d] + (1 - r2) * solutions[s].parameters[d]));
						candidate.parameters[d] = std::clamp(candidate.parameters[d], bounds.lower[d], bounds.upper[d]);
					}
				}
				else
				{
					for (std::size_t d{}; d < Dim; ++d)
					{
						const float r = rng::uniform();
						candidate.parameters[d] = solutions[s].parameters[d] +
							2.0f * r * (teacher[d] - solutions[s].parameters[d]);
						candidate.parameters[d] = std::clamp(candidate.parameters[d], bounds.lower[d], bounds.upper[d]);
					}
				}

				candidate.fitness = this->evaluate(candidate.parameters);

				if (candidate.fitness < solutions[s].fitness)
					solutions[s] = candidate;
			}

			for (std::size_t s{}; s < n_solutions; ++s)
			{
				std::size_t r = rng::index(n_solutions - 1);
				if (r >= s)
					++r;

				const float dir = (solutions[s].fitness < solutions[r].fitness) ? 1.0f : -1.0f;
				solution candidate{};

				for (std::size_t d{}; d < Dim; ++d)
				{
					const float r1 = rng::uniform();
					const float r2 = rng::uniform();

					candidate.parameters[d] = solutions[s].parameters[d] +
						dir * r1 * (solutions[s].parameters[d] - solutions[r].parameters[d]) +
						r2 * (solutions[s].parameters[d] - old_solutions[s].parameters[d]);
					candidate.parameters[d] = std::clamp(candidate.parameters[d], bounds.lower[d], bounds.upper[d]);
				}

				candidate.fitness = this->evaluate(candidate.parameters);

				if (candidate.fitness < solutions[s].fitness)
					solutions[s] = candidate;
			}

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