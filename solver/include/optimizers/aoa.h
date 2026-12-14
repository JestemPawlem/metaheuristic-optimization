#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "optimization_types.h"
#include "optimizer.h"
#include "problems/optimization_problem.h"
#include "random.h"


template <std::size_t Dim>
class archimedes_optimization_algorithm : public optimizer<Dim>
{
public:
	struct parameters
	{
		std::size_t n_solutions{};
		float c1{};
		float c2{};
		float c3{};
		float c4{};
	};

	archimedes_optimization_algorithm(
		const optimization_problem<Dim>& problem,
		std::size_t max_evaluations,
		const parameters& parameters) :
		optimizer<Dim>(problem, max_evaluations),
		parameters_(parameters)
	{}

	metadata_list metadata() const noexcept override
	{
		return {
			{ "algorithm", "aoa" },
			{ "n_solutions", std::to_string(parameters_.n_solutions) },
			{ "aoa_c1", std::to_string(parameters_.c1) },
			{ "aoa_c2", std::to_string(parameters_.c2) },
			{ "aoa_c3", std::to_string(parameters_.c3) },
			{ "aoa_c4", std::to_string(parameters_.c4) }
		};
	}


protected:
	void run() override
	{
		constexpr float eps = std::numeric_limits<float>::min();
		constexpr float u = 1.0f;
		constexpr float l = 0.1f;

		const optimization_bounds<Dim>& bounds = this->bounds();
		const auto& [n_solutions, c1, c2, c3, c4] = parameters_;

		std::vector<solution> solutions(n_solutions);
		solution best{};

		for (std::size_t s{}; s < n_solutions; ++s)
		{
			for (std::size_t d{}; d < Dim; ++d)
			{
				solutions[s].parameters[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);
				solutions[s].acceleration[d] = rng::uniform(bounds.lower[d], bounds.upper[d]);
			}
			solutions[s].density = rng::uniform();
			solutions[s].volume = rng::uniform();

			const float fitness = this->evaluate(solutions[s].parameters);
			solutions[s].fitness = fitness;

			if (s == 0 || fitness < best.fitness)
				best = solutions[s];
		}

		std::size_t iteration{};

		while (this->has_budget())
		{
			const float progress = this->progress();
			const float tf = std::exp(progress - 1.0f);
			const float d_factor = std::exp(1.0f - progress) - progress;

			for (std::size_t s{}; s < n_solutions; ++s)
			{
				solutions[s].density += rng::uniform() * (best.density - solutions[s].density);
				solutions[s].volume += rng::uniform() * (best.volume - solutions[s].volume);

				const float denom = solutions[s].density * solutions[s].volume + eps;
				if (tf <= 0.5f)
				{
					const std::size_t r = rng::index(n_solutions);
					for (std::size_t d{}; d < Dim; ++d)
						solutions[s].acceleration[d] = (solutions[r].density +
							solutions[r].volume * solutions[r].acceleration[d]) / denom;
				}
				else
				{
					for (std::size_t d{}; d < Dim; ++d)
						solutions[s].acceleration[d] = (best.density +
							best.volume * best.acceleration[d]) / denom;
				}
			}

			std::array<float, Dim> min_acc = solutions[0].acceleration;
			std::array<float, Dim> max_acc = solutions[0].acceleration;
			for (std::size_t s{}; s < n_solutions; ++s)
			{
				for (std::size_t d{}; d < Dim; ++d)
				{
					min_acc[d] = std::min(min_acc[d], solutions[s].acceleration[d]);
					max_acc[d] = std::max(max_acc[d], solutions[s].acceleration[d]);
				}
			}

			for (std::size_t s{}; s < n_solutions; ++s)
			{
				if (tf <= 0.5f)
				{
					const std::size_t r = rng::index(n_solutions);
					for (std::size_t d{}; d < Dim; ++d)
					{
						const float range = max_acc[d] - min_acc[d];
						const float norm = (range > eps)
							? (solutions[s].acceleration[d] - min_acc[d]) / range
							: 0.5f;

						const float acc_norm = (u - l) * norm + l;

						solutions[s].parameters[d] +=
							c1 * rng::uniform() * acc_norm * d_factor *
							(solutions[r].parameters[d] - solutions[s].parameters[d]);
					}
				}
				else
				{
					const float t_flag = c3 * tf;
					for (std::size_t d{}; d < Dim; ++d)
					{
						const float range = max_acc[d] - min_acc[d];
						const float norm = (range > eps)
							? (solutions[s].acceleration[d] - min_acc[d]) / range
							: 0.5f;

						const float acc_norm = (u - l) * norm + l;

						const float p = 2.0f * rng::uniform() - c4;
						const float dir = (p <= 0.5f) ? 1.0f : -1.0f;

						solutions[s].parameters[d] = best.parameters[d] +
							dir * c2 * rng::uniform() * acc_norm * d_factor *
							(t_flag * best.parameters[d] - solutions[s].parameters[d]);
					}
				}

				for (std::size_t d{}; d < Dim; ++d)
				{
					solutions[s].parameters[d] = std::clamp(
						solutions[s].parameters[d],
						bounds.lower[d],
						bounds.upper[d]);
				}

				const float fitness = this->evaluate(solutions[s].parameters);
				solutions[s].fitness = fitness;

				if (fitness < best.fitness)
					best = solutions[s];
			}

			this->report_iteration(++iteration);
		}
	}


private:
	const parameters parameters_;

	struct solution
	{
		std::array<float, Dim> parameters{};
		std::array<float, Dim> acceleration{};
		float density{};
		float volume{};
		float fitness{};
	};
};