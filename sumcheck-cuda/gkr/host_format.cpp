#include <mcl/bls12_381.hpp>

#include <cstdint>
#include <string>

struct fp {
  uint64_t limb[4];
};

void init_bls()
{
  mcl::bn::initPairing(mcl::BLS12_381);
}

std::string dec(const fp& v)
{
  uint8_t buf[32];
  for (int limb = 0; limb < 4; ++limb) {
    uint64_t x = v.limb[limb];
    for (int i = 0; i < 8; ++i) {
      buf[(limb * 8) + i] = static_cast<uint8_t>(x & 0xffU);
      x >>= 8;
    }
  }

  mcl::bn::Fr out;
  out.setLittleEndianMod(buf, sizeof(buf));
  return out.getStr(10);
}
