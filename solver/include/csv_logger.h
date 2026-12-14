#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "optimization_types.h"
#include "optimizers/optimizer.h"
#include "problems/optimization_problem.h"


class csv_logger
{
public:
    csv_logger(std::filesystem::path dir, std::string_view run_id) :
        path_(std::move(dir) / ("run_" + std::string(run_id) + ".csv"))
    {
        if (!path_.parent_path().empty())
            std::filesystem::create_directories(path_.parent_path());
    }

    template <std::size_t Dim>
    void log(
        const optimizer<Dim>& opt,
        const optimization_problem<Dim>& problem,
        const std::vector<optimization_result<Dim>>& results) const
    {
        std::ofstream file(path_);
        if (!file.is_open())
            return;

        const metadata_list problem_meta = problem.metadata();
        const metadata_list opt_meta = opt.metadata();

        write_header(file, problem, problem_meta, opt_meta);

        for (std::size_t i{}; i < results.size(); ++i)
        {
            file << (i + 1);

            for (std::size_t d{}; d < Dim; ++d)
                file << ',' << results[i].best_parameters[d];

            file << ',' << results[i].best_fitness;

            for (float m : results[i].metrics)
                file << ',' << m;

            file << ',' << results[i].n_evaluations
                << ',' << opt.max_evaluations();

            for (const auto& [_, value] : problem_meta)
                file << ',' << value;

            for (const auto& [_, value] : opt_meta)
                file << ',' << value;

            file << '\n';
        }
    }

    const std::filesystem::path& path() const noexcept
    {
        return path_;
    }

private:
    std::filesystem::path path_;

    template <std::size_t Dim>
    void write_header(
        std::ofstream& file,
        const optimization_problem<Dim>& problem,
        const metadata_list& problem_meta,
        const metadata_list& opt_meta) const
    {
        file << "run";

        for (std::string_view name : problem.parameter_names())
            file << ',' << name;

        file << ",fitness";

        for (std::string_view metric : problem.metric_names())
            file << ',' << metric;

        file << ",n_evaluations,max_evaluations";

        for (const auto& [name, _] : problem_meta)
            file << ',' << name;

        for (const auto& [name, _] : opt_meta)
            file << ',' << name;

        file << '\n';
    }
};