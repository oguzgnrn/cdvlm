/* Compressed domain statistics dump for the HM decoder. See CdStats.h. */
#include "CdStats.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "TLibCommon/TComDataCU.h"
#include "TLibCommon/TComPic.h"
#include "TLibCommon/TComRom.h"
#include "TLibCommon/TComSlice.h"

namespace
{
  const char MAGIC[4] = { 'C', 'D', 'S', '1' };
  const int  MAX_REFS = 16;

  struct PictureHeader
  {
    char magic[4];
    int  headerBytes;
    int  poc;
    int  decodeOrder;
    int  sliceType;      // 0 = B, 1 = P, 2 = I (HM SliceType)
    int  temporalId;
    int  sliceQp;
    int  nalUnitType;
    int  isReferenced;
    int  width;
    int  height;
    int  block;
    int  bw;
    int  bh;
    int  ctuSize;
    int  ctuW;
    int  ctuH;
    int  numChannels;
    int  numRef[2];
    int  refPoc[2][MAX_REFS];
  };
}

CdStats& CdStats::get()
{
  static CdStats instance;
  return instance;
}

CdStats::CdStats()
: m_enabled(false), m_parseOnly(false), m_block(16), m_fp(NULL), m_pic(NULL),
  m_width(0), m_height(0), m_bw(0), m_bh(0), m_ctuW(0), m_ctuH(0), m_ctuSize(0), m_decodeOrder(0)
{
  const char* path = getenv("CD_STATS_FILE");
  const char* blk  = getenv("CD_BLOCK");
  const char* po   = getenv("CD_PARSE_ONLY");
  if (blk && atoi(blk) >= 4)
  {
    m_block = atoi(blk);
  }
  m_parseOnly = (po && atoi(po) != 0);
  if (path && path[0])
  {
    m_fp = fopen(path, "wb");
    if (!m_fp)
    {
      fprintf(stderr, "CdStats: cannot open %s\n", path);
      exit(1);
    }
    m_enabled = true;
  }
}

CdStats::~CdStats()
{
  if (m_fp)
  {
    fclose(m_fp);
  }
}

void CdStats::beginPicture(TComPic* pic)
{
  const TComSPS& sps = pic->getPicSym()->getSPS();
  m_pic     = pic;
  m_width   = sps.getPicWidthInLumaSamples();
  m_height  = sps.getPicHeightInLumaSamples();
  m_bw      = (m_width  + m_block - 1) / m_block;
  m_bh      = (m_height + m_block - 1) / m_block;
  m_ctuSize = sps.getMaxCUWidth();
  m_ctuW    = pic->getPicSym()->getFrameWidthInCtus();
  m_ctuH    = pic->getPicSym()->getFrameHeightInCtus();
  m_grid.assign(size_t(NUM_CHANNELS) * m_bw * m_bh, 0.0f);
  m_ctuBits.assign(size_t(m_ctuW) * m_ctuH, 0);
}

void CdStats::onCoeffBlock(TComDataCU* ctu, unsigned absPartIdx, int compID, const int* coef, unsigned width, unsigned height)
{
  if (!m_enabled)
  {
    return;
  }
  if (m_pic != ctu->getPic())
  {
    beginPicture(ctu->getPic());
  }
  double sumAbs = 0.0, sumSq = 0.0;
  int    nnz = 0;
  const unsigned n = width * height;
  for (unsigned i = 0; i < n; i++)
  {
    const int c = coef[i];
    if (c != 0)
    {
      const double a = std::abs((double)c);
      sumAbs += a;
      sumSq  += a * a;
      nnz++;
    }
  }
  if (nnz == 0)
  {
    return;
  }
  // The block is attributed to the grid cell of its top left luma sample. Transform blocks are at most
  // 32x32, so with a grid of 32 or coarser this is exact; with a finer grid the energy of a large
  // transform block is spread evenly over the cells that it covers.
  const unsigned raster = g_auiZscanToRaster[absPartIdx];
  const int x0 = ctu->getCUPelX() + g_auiRasterToPelX[raster];
  const int y0 = ctu->getCUPelY() + g_auiRasterToPelY[raster];
  const ComponentID comp = ComponentID(compID);
  const int lumaW = (int)(width  << ctu->getPic()->getComponentScaleX(comp));
  const int lumaH = (int)(height << ctu->getPic()->getComponentScaleY(comp));
  const int bx0 = x0 / m_block, by0 = y0 / m_block;
  int bx1 = (x0 + lumaW - 1) / m_block, by1 = (y0 + lumaH - 1) / m_block;
  if (bx1 >= m_bw) { bx1 = m_bw - 1; }
  if (by1 >= m_bh) { by1 = m_bh - 1; }
  const int cells = (bx1 - bx0 + 1) * (by1 - by0 + 1);
  if (cells <= 0)
  {
    return;
  }
  const float fa = float(sumAbs / cells), fs = float(sumSq / cells), fn = float(double(nnz) / cells);
  const size_t plane = size_t(m_bw) * m_bh;
  for (int by = by0; by <= by1; by++)
  {
    for (int bx = bx0; bx <= bx1; bx++)
    {
      const size_t b = size_t(by) * m_bw + bx;
      if (compID == 0)
      {
        m_grid[CH_COEF_ABS_Y * plane + b] += fa;
        m_grid[CH_COEF_SQ_Y  * plane + b] += fs;
        m_grid[CH_COEF_NNZ_Y * plane + b] += fn;
      }
      else
      {
        m_grid[CH_COEF_ABS_C * plane + b] += fa;
        m_grid[CH_COEF_NNZ_C * plane + b] += fn;
      }
    }
  }
}

void CdStats::onCtuParsed(TComDataCU* ctu, unsigned bits)
{
  if (!m_enabled)
  {
    return;
  }
  TComPic* pic = ctu->getPic();
  if (m_pic != pic)
  {
    beginPicture(pic);
  }
  const TComSlice* slice = ctu->getSlice();
  const int curPoc = slice->getPOC();
  const unsigned numPart = pic->getNumPartitionsInCtu();
  const size_t plane = size_t(m_bw) * m_bh;
  const int ctuX = ctu->getCUPelX(), ctuY = ctu->getCUPelY();

  const unsigned ctuAddr = ctu->getCtuRsAddr();
  if (ctuAddr < m_ctuBits.size())
  {
    m_ctuBits[ctuAddr] += (int)bits;
  }

  for (unsigned z = 0; z < numPart; z++)
  {
    const unsigned raster = g_auiZscanToRaster[z];
    const int x = ctuX + g_auiRasterToPelX[raster];
    const int y = ctuY + g_auiRasterToPelY[raster];
    if (x >= m_width || y >= m_height)
    {
      continue;
    }
    const size_t b = size_t(y / m_block) * m_bw + (x / m_block);
    m_grid[CH_UNITS   * plane + b] += 1.0f;
    m_grid[CH_DEPTH   * plane + b] += (float)ctu->getDepth(z);
    m_grid[CH_TRDEPTH * plane + b] += (float)ctu->getTransformIdx(z);
    m_grid[CH_QP      * plane + b] += (float)ctu->getQP(z);
    if (ctu->getPartitionSize(z) != SIZE_2Nx2N)
    {
      m_grid[CH_NONSQUARE * plane + b] += 1.0f;
    }
    if (ctu->getPredictionMode(z) == MODE_INTRA)
    {
      m_grid[CH_INTRA * plane + b] += 1.0f;
      continue;
    }
    if (ctu->getSkipFlag(z))
    {
      m_grid[CH_SKIP * plane + b] += 1.0f;
    }
    else if (ctu->getMergeFlag(z))
    {
      m_grid[CH_MERGE * plane + b] += 1.0f;
    }
    // Motion, expressed as displacement of the content per picture in display order, in luma samples.
    double vx = 0.0, vy = 0.0;
    int    used = 0;
    for (int list = 0; list < 2; list++)
    {
      const TComCUMvField* field = ctu->getCUMvField(RefPicList(list));
      const int refIdx = field->getRefIdx(z);
      if (refIdx < 0)
      {
        continue;
      }
      const int dPoc = curPoc - slice->getRefPOC(RefPicList(list), refIdx);
      if (dPoc == 0)
      {
        continue;
      }
      const TComMv& mv = field->getMv(z);
      vx += -0.25 * mv.getHor() / dPoc;
      vy += -0.25 * mv.getVer() / dPoc;
      used++;
    }
    if (used == 2)
    {
      vx *= 0.5;
      vy *= 0.5;
      m_grid[CH_BI * plane + b] += 1.0f;
    }
    if (used > 0)
    {
      m_grid[CH_MVX   * plane + b] += (float)vx;
      m_grid[CH_MVY   * plane + b] += (float)vy;
      m_grid[CH_MVMAG * plane + b] += (float)std::sqrt(vx * vx + vy * vy);
    }
  }
}

void CdStats::endPicture(TComPic* pic, TComSlice* slice)
{
  if (!m_enabled)
  {
    return;
  }
  if (m_pic != pic)
  {
    // picture without any parsed CTU (should not happen); write an empty grid
    beginPicture(pic);
  }
  PictureHeader h;
  memset(&h, 0, sizeof(h));
  memcpy(h.magic, MAGIC, 4);
  h.headerBytes  = (int)sizeof(PictureHeader);
  h.poc          = slice->getPOC();
  h.decodeOrder  = m_decodeOrder++;
  h.sliceType    = (int)slice->getSliceType();
  h.temporalId   = (int)slice->getTLayer();
  h.sliceQp      = slice->getSliceQp();
  h.nalUnitType  = (int)slice->getNalUnitType();
  h.isReferenced = slice->isReferenced() ? 1 : 0;
  h.width        = m_width;
  h.height       = m_height;
  h.block        = m_block;
  h.bw           = m_bw;
  h.bh           = m_bh;
  h.ctuSize      = (int)m_ctuSize;
  h.ctuW         = m_ctuW;
  h.ctuH         = m_ctuH;
  h.numChannels  = NUM_CHANNELS;
  for (int list = 0; list < 2; list++)
  {
    int n = slice->isIntra() ? 0 : slice->getNumRefIdx(RefPicList(list));
    if (n > MAX_REFS)
    {
      n = MAX_REFS;
    }
    h.numRef[list] = n;
    for (int i = 0; i < n; i++)
    {
      h.refPoc[list][i] = slice->getRefPOC(RefPicList(list), i);
    }
  }
  fwrite(&h, sizeof(h), 1, m_fp);
  fwrite(m_ctuBits.data(), sizeof(int), m_ctuBits.size(), m_fp);
  fwrite(m_grid.data(), sizeof(float), m_grid.size(), m_fp);
  m_pic = NULL;
}
