#include <mcl/bls12_381.hpp>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using mcl::bn::Fr;

namespace {

struct SparseEntry {
  uint64_t index;
  Fr value;
};

struct Instance {
  int nv = 0;
  std::vector<SparseEntry> f1;
  std::vector<Fr> f2;
  std::vector<Fr> f3;
  std::vector<Fr> g;
  Fr rust_claimed_sum;
  Fr rust_direct_sum;
};

Fr limbs_to_fr(uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3)
{
  uint8_t buf[32];
  for (int limb = 0; limb < 4; ++limb) {
    uint64_t x = limb == 0 ? l0 : limb == 1 ? l1 : limb == 2 ? l2 : l3;
    for (int i = 0; i < 8; ++i) {
      buf[(limb * 8) + i] = static_cast<uint8_t>(x & 0xff);
      x >>= 8;
    }
  }
  Fr out;
  out.setLittleEndianMod(buf, sizeof(buf));
  return out;
}

Fr one()
{
  Fr x;
  x = 1;
  return x;
}

Fr zero()
{
  Fr x;
  x.clear();
  return x;
}

Fr lagrange_weight(uint32_t bits, const std::vector<Fr>& point)
{
  Fr acc = one();
  for (size_t i = 0; i < point.size(); ++i) {
    const Fr& term_ref = point[i];
    if ((bits >> i) & 1U) {
      Fr::mul(acc, acc, term_ref);
    } else {
      Fr one_minus_r;
      Fr::sub(one_minus_r, one(), term_ref);
      Fr::mul(acc, acc, one_minus_r);
    }
  }
  return acc;
}

Fr eval_dense_mle(std::vector<Fr> values, const std::vector<Fr>& point)
{
  size_t active = values.size();
  for (const Fr& r : point) {
    Fr one_minus_r;
    Fr::sub(one_minus_r, one(), r);
    for (size_t i = 0; i < active; i += 2) {
      Fr left;
      Fr right;
      Fr sum;
      Fr::mul(left, values[i], one_minus_r);
      Fr::mul(right, values[i + 1], r);
      Fr::add(sum, left, right);
      values[i / 2] = sum;
    }
    active /= 2;
  }
  return values[0];
}

Instance load_instance(const std::string& path)
{
  std::ifstream in(path);
  if (!in) throw std::runtime_error("failed to open instance file: " + path);

  Instance inst;
  std::string tag;
  while (in >> tag) {
    if (tag == "nv") {
      in >> inst.nv;
    } else if (tag == "modulus") {
      uint64_t l0, l1, l2, l3;
      in >> l0 >> l1 >> l2 >> l3;
    } else if (tag == "f1_count") {
      size_t count;
      in >> count;
      inst.f1.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t index;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> index >> l0 >> l1 >> l2 >> l3;
        inst.f1.push_back({index, limbs_to_fr(l0, l1, l2, l3)});
      }
    } else if (tag == "f2_count") {
      size_t count;
      in >> count;
      inst.f2.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> l0 >> l1 >> l2 >> l3;
        inst.f2.push_back(limbs_to_fr(l0, l1, l2, l3));
      }
    } else if (tag == "f3_count") {
      size_t count;
      in >> count;
      inst.f3.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> l0 >> l1 >> l2 >> l3;
        inst.f3.push_back(limbs_to_fr(l0, l1, l2, l3));
      }
    } else if (tag == "g_count") {
      size_t count;
      in >> count;
      inst.g.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> l0 >> l1 >> l2 >> l3;
        inst.g.push_back(limbs_to_fr(l0, l1, l2, l3));
      }
    } else if (tag == "rust_claimed_sum") {
      uint64_t l0, l1, l2, l3;
      in >> l0 >> l1 >> l2 >> l3;
      inst.rust_claimed_sum = limbs_to_fr(l0, l1, l2, l3);
    } else if (tag == "rust_direct_sum") {
      uint64_t l0, l1, l2, l3;
      in >> l0 >> l1 >> l2 >> l3;
      inst.rust_direct_sum = limbs_to_fr(l0, l1, l2, l3);
    } else {
      throw std::runtime_error("unexpected tag: " + tag);
    }
  }
  return inst;
}

std::string dec(const Fr& v) { return v.getStr(10); }

} // namespace

int main(int argc, char** argv)
{
  mcl::bn::initPairing(mcl::BLS12_381);

  const std::string path =
    argc > 1 ? argv[1] : std::string("/home/tkgong/sumcheck/sumcheck-c/rust_gkr_instance_nv10.txt");
  const Instance inst = load_instance(path);
  const uint64_t mask = (1ULL << inst.nv) - 1ULL;

  Fr cpp_claimed_sum = zero();
  for (const auto& entry : inst.f1) {
    const uint64_t g_bits = entry.index & mask;
    const uint64_t x_bits = (entry.index >> inst.nv) & mask;
    const uint64_t y_bits = (entry.index >> (2 * inst.nv)) & mask;
    Fr f1_at_g;
    Fr temp;
    Fr prod;
    Fr::mul(f1_at_g, entry.value, lagrange_weight(g_bits, inst.g));
    Fr::mul(temp, inst.f2[x_bits], inst.f3[y_bits]);
    Fr::mul(prod, f1_at_g, temp);
    Fr::add(cpp_claimed_sum, cpp_claimed_sum, prod);
  }

  std::cout << "cpp_claimed_sum=" << dec(cpp_claimed_sum) << '\n';
  std::cout << "rust_claimed_sum=" << dec(inst.rust_claimed_sum) << '\n';
  std::cout << "rust_direct_sum=" << dec(inst.rust_direct_sum) << '\n';
  std::cout << "claimed_sum_match=" << ((cpp_claimed_sum == inst.rust_claimed_sum && cpp_claimed_sum == inst.rust_direct_sum) ? "true" : "false") << '\n';

  return (cpp_claimed_sum == inst.rust_claimed_sum && cpp_claimed_sum == inst.rust_direct_sum)
           ? 0
           : 1;
}
