
#include <blas.hh>
#include <complex>
#include <iostream>

using namespace clap;

int main() {
  using C = std::complex<float>;
  C A[4] = {C{1, 0}, C{2, 1}, C{3, -1}, C{4, 0}};
  C x[2] = {C{1, 1}, C{2, 0}};
  C y[2] = {};
  C alpha{1, 0}, beta{0, 0};
  auto b = BlasFactory::create();
  b->gemv(Layout::ColMajor, Transpose::NoTrans, 2, 2, &alpha, A, 2, x, 1, &beta,
          y, 1);
  std::cout << y[0] << " " << y[1] << "\n";
  return 0;
}
