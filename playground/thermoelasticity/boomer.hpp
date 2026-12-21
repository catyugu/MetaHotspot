#pragma once

#include <HYPRE.h>
#include <HYPRE_IJ_mv.h>
#include <HYPRE_parcsr_ls.h>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace thermo::detail {

    // One process-local, non-MPI hypre runtime. All IJ objects belong to one solve.
    class Boomer {
        static void check(int code)
        {
            if (!code)
                return;
            char message[256] {};
            HYPRE_DescribeError(code, message);
            HYPRE_ClearAllErrors();
            throw std::runtime_error(std::string("hypre: ") + message);
        }
        struct Runtime {
            Runtime() { check(HYPRE_Initialize()); }
            ~Runtime() { HYPRE_Finalize(); }
        };
        HYPRE_IJMatrix matrix {};
        HYPRE_IJVector rhs {}, solution {};
        HYPRE_ParCSRMatrix A {};
        HYPRE_ParVector b {}, x {};
        HYPRE_Solver solver {};
        std::vector<int> rows;

        void vector(HYPRE_IJVector& v, HYPRE_ParVector& object)
        {
            check(HYPRE_IJVectorCreate(0, 0, rows.back(), &v));
            check(HYPRE_IJVectorSetObjectType(v, HYPRE_PARCSR));
            check(HYPRE_IJVectorInitialize(v));
            check(HYPRE_IJVectorAssemble(v));
            void* data;
            check(HYPRE_IJVectorGetObject(v, &data));
            object = static_cast<HYPRE_ParVector>(data);
        }

    public:
        Boomer() = default;
        Boomer(const Boomer&) = delete;
        Boomer& operator=(const Boomer&) = delete;
        ~Boomer()
        {
            if (solver)
                HYPRE_BoomerAMGDestroy(solver);
            if (solution)
                HYPRE_IJVectorDestroy(solution);
            if (rhs)
                HYPRE_IJVectorDestroy(rhs);
            if (matrix)
                HYPRE_IJMatrixDestroy(matrix);
        }

        void begin(int size)
        {
            static Runtime runtime;
            rows.resize(size);
            std::iota(rows.begin(), rows.end(), 0);
            check(HYPRE_IJMatrixCreate(0, 0, size - 1, 0, size - 1, &matrix));
            check(HYPRE_IJMatrixSetObjectType(matrix, HYPRE_PARCSR));
            check(HYPRE_IJMatrixInitialize(matrix));
        }

        void add(int n, const int* indices, const double* values)
        {
            int widths[24], columns[24 * 24];
            for (int i = 0; i < n; ++i) {
                widths[i] = n;
                std::copy_n(indices, n, columns + i * n);
            }
            check(HYPRE_IJMatrixAddToValues(matrix, n, widths, indices, columns, values));
        }

        void setup()
        {
            check(HYPRE_IJMatrixAssemble(matrix));
            void* data;
            check(HYPRE_IJMatrixGetObject(matrix, &data));
            A = static_cast<HYPRE_ParCSRMatrix>(data);
            vector(rhs, b);
            vector(solution, x);
            check(HYPRE_BoomerAMGCreate(&solver));
            check(HYPRE_BoomerAMGSetNumFunctions(solver, 3));
            check(HYPRE_BoomerAMGSetNodal(solver, 0));
            check(HYPRE_BoomerAMGSetCoarsenType(solver, 10)); // HMIS
            check(HYPRE_BoomerAMGSetStrongThreshold(solver, 0.75));
            check(HYPRE_BoomerAMGSetInterpType(solver, 6)); // extended+i
            check(HYPRE_BoomerAMGSetPMaxElmts(solver, 4));
            check(HYPRE_BoomerAMGSetNumSweeps(solver, 1));
            check(HYPRE_BoomerAMGSetRelaxType(solver, 6)); // symmetric hybrid GS
            check(HYPRE_BoomerAMGSetCycleRelaxType(solver, 9, 3));
            check(HYPRE_BoomerAMGSetCycleType(solver, 1));
            check(HYPRE_BoomerAMGSetMaxIter(solver, 1));
            check(HYPRE_BoomerAMGSetTol(solver, 0));
            check(HYPRE_BoomerAMGSetup(solver, A, b, x));
        }

        void apply(const double* load, double* correction)
        {
            int n = static_cast<int>(rows.size());
            check(HYPRE_IJVectorSetValues(rhs, n, rows.data(), load));
            check(HYPRE_ParVectorSetConstantValues(x, 0));
            check(HYPRE_BoomerAMGSolve(solver, A, b, x));
            check(HYPRE_IJVectorGetValues(solution, n, rows.data(), correction));
        }
    };
} // namespace thermo::detail
