// Distance estimation and the BIONJ starting tree.
#pragma once
#include "align.h"
#include "kernels.h"
#include "model.h"
#include "tree.h"
#include "util.h"
std::vector<float> simpleDistances(const Patterns& p, const Kernels& K, Pool& tp, double alpha);
std::vector<float> modelDistances(const Patterns& p, const Model& m, double alpha, Pool& tp);
Tree bionj(std::vector<float> d, int n, const Kernels& K, Pool& tp);
