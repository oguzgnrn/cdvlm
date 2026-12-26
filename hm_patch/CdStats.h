/* Compressed domain statistics dump for the HM decoder.
 *
 * Collects, per picture, block level statistics that are available after
 * entropy parsing (no pixel reconstruction needed): prediction mode, skip and
 * merge flags, coding quadtree depth, motion vectors, QP and the quantised
 * transform coefficient levels. Controlled by environment variables:
 *
 *   CD_STATS_FILE   output file (binary records, see cdvlm/reader.py)
 *   CD_BLOCK        aggregation block size in luma samples (default 16)
 *   CD_PARSE_ONLY   1 = skip reconstruction, deblocking and SAO
 *
 * Only standard H.265 syntax is read; the bitstream is not changed.
 */
#ifndef __CDSTATS__
#define __CDSTATS__

#include <cstdio>
#include <vector>

class TComDataCU;
class TComPic;
class TComSlice;

class CdStats
{
public:
  enum Channel
  {
    CH_UNITS = 0,   ///< number of 4x4 units inside the picture
    CH_INTRA,       ///< units in intra CUs
    CH_SKIP,        ///< units in skipped CUs
    CH_MERGE,       ///< units in merge PUs that are not skipped
    CH_BI,          ///< units with bi prediction
    CH_DEPTH,       ///< sum of CU quadtree depth
    CH_TRDEPTH,     ///< sum of transform tree depth
    CH_NONSQUARE,   ///< units in CUs whose partition is not 2Nx2N
    CH_QP,          ///< sum of luma QP
    CH_MVX,         ///< sum of horizontal motion, luma samples per picture
    CH_MVY,         ///< sum of vertical motion, luma samples per picture
    CH_MVMAG,       ///< sum of motion magnitude, luma samples per picture
    CH_COEF_ABS_Y,  ///< sum of |level|, luma
    CH_COEF_SQ_Y,   ///< sum of level^2, luma
    CH_COEF_NNZ_Y,  ///< number of non zero levels, luma
    CH_COEF_ABS_C,  ///< sum of |level|, chroma
    CH_COEF_NNZ_C,  ///< number of non zero levels, chroma
    NUM_CHANNELS
  };

  static CdStats& get();

  bool enabled()   const { return m_enabled; }
  bool parseOnly() const { return m_parseOnly; }

  /// called from TDecSbac::parseCoeffNxN after the levels of one transform block were parsed
  void onCoeffBlock(TComDataCU* ctu, unsigned absPartIdx, int compID, const int* coef, unsigned width, unsigned height);
  /// called from TDecSlice::decompressSlice after one CTU was parsed
  void onCtuParsed(TComDataCU* ctu, unsigned bits);
  /// called from TDecGop::filterPicture when all slices of a picture are done
  void endPicture(TComPic* pic, TComSlice* slice);

private:
  CdStats();
  ~CdStats();
  void beginPicture(TComPic* pic);

  bool   m_enabled;
  bool   m_parseOnly;
  int    m_block;
  FILE*  m_fp;

  TComPic* m_pic;      ///< picture that is being collected
  int    m_width, m_height;
  int    m_bw, m_bh;   ///< grid size in blocks
  int    m_ctuW, m_ctuH;
  unsigned m_ctuSize;
  int    m_decodeOrder;
  std::vector<float> m_grid;    ///< NUM_CHANNELS * m_bh * m_bw
  std::vector<int>   m_ctuBits; ///< m_ctuH * m_ctuW
};

#endif
