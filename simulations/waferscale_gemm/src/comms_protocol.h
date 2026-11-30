#pragma once
#include <cstdint>
#include <cstddef>
#include <string>

namespace gemmWS {
    // Matrices: AB = C
    // Sizes. A: M*K, B: K*N, C: M*N
    // Everything is row-major
    static constexpr int M = 150;   // Must be divisible by ROW_BLK_CNT
    static constexpr int K = 60;
    static constexpr int N = 200;   // Must be divisible by COL_BLK_CNT
    using element_t = int64_t;
    // Parameters for randomly initializing a matrix
    static constexpr int RNG_P1 = 7;
    static constexpr int RNG_P2 = 13;
    static constexpr int SEED_A = 321;
    static constexpr int SEED_B = 37;
    // @brief Cheap pseudorandom number genreator to fill a matrix
    // @note Element (i,j) is assigned (i*p1 + j*p2 + seed) % 51
    // @param pos    (int)       Position of the element in the matrix
    // @param colCnt (int)       The number of columns of the matrix
    // @param p1     (int)       A parameter of the RNG
    // @param p2     (int)       A parameter of the RNG
    // @param seed   (int)       The seed for random number generation
    // @return elem  (element_t) The randomized element
    static constexpr element_t matPrng(int pos, int colCnt, int p1, int p2, int seed) {
        int i = pos / colCnt;
        int j = pos % colCnt;
        return (i*p1 + j*p2 + seed) % 51;
    }

    // Divide A into several row blocks and B into several column blocks. Each
    // ASIC computes a tile, which is the product of 1 row block and 1 column
    // block
    // For example,
    // +--------+--------+--------+
    // | Tile 0 | Tile 1 | Tile 2 |
    // +--------+--------+--------+
    // | Tile 3 | Tile 4 | Tile 5 |
    // +--------+--------+--------+
    // Tile 4 has tileRow=1 and tileCol = 1.
    static constexpr int ROW_BLK_CNT = 2;
    static constexpr int COL_BLK_CNT = 4;
    using tileRowCol_t = uint32_t;  // Changing this affects header structure
    constexpr tileRowCol_t getTileRow(int asicId) {return asicId / COL_BLK_CNT;}
    constexpr tileRowCol_t getTileCol(int asicId) {return asicId % COL_BLK_CNT;}
    constexpr int getRowBlockStart(int asicId) {
        return getTileRow(asicId) * (M/ROW_BLK_CNT);}
    constexpr int getRowBlockEnd  (int asicId) {
        return (getTileRow(asicId) + 1) * (M/ROW_BLK_CNT);}
    constexpr int getColBlockStart(int asicId) {
        return getTileCol(asicId) * (N/COL_BLK_CNT);};
    constexpr int getColBlockEnd  (int asicId) {
        return (getTileCol(asicId) + 1) * (N/COL_BLK_CNT);}

    // Chiplets
    using nodeId_t = uint32_t;
    static constexpr nodeId_t CPU_NODES[]  = {0};
    static constexpr nodeId_t ASIC_NODES[] = {1, 2, 3, 4, 5, 6, 7, 8};
    static constexpr nodeId_t MEM_NODES[]  = {9};
    static constexpr nodeId_t TRANSIT_ROUTER_NODES[] = {};

    static constexpr int ASIC_CNT = sizeof(ASIC_NODES) / sizeof(nodeId_t);
    static constexpr int MEM_CNT  = sizeof(MEM_NODES) / sizeof(nodeId_t);
    static constexpr int CPU_CNT  = sizeof(CPU_NODES) / sizeof(nodeId_t);
    static constexpr int TRANSIT_ROUTER_CNT = sizeof(TRANSIT_ROUTER_NODES) / sizeof(nodeId_t);
    static constexpr int NODE_CNT = ASIC_CNT + MEM_CNT + CPU_CNT + TRANSIT_ROUTER_CNT;
    static_assert(ROW_BLK_CNT * COL_BLK_CNT == ASIC_CNT,
                  "Number of tiles does not equal number of ASICs");
    static_assert(M % ROW_BLK_CNT == 0,
                  "Cannot split matrix A's rows into ROW_BLK_CNT blocks");
    static_assert(N % COL_BLK_CNT == 0,
                  "Cannot split matrix B's columns into COL_BLK_CNT blocks");
    
    // Cache coherence
    enum class CacheSharingPolicy: uint16_t {SHARED, PRIVATE};
    constexpr int getMemId(int asicId, CacheSharingPolicy p) {return
        (p == CacheSharingPolicy::SHARED) ? 0 : asicId;
    }

    // Message format
    static constexpr int FLIT_SIZE = 32;    // Unit: byte
    enum class Opcode: uint16_t {RD_REQ, WR_REQ, RD_RSP, WR_ACK};
    enum class Payload: uint16_t {A_BLOCK, B_BLOCK, C_TILE};

    inline std::string opcodeName(Opcode opcode) {return
        (opcode == Opcode::RD_REQ) ? "RD_REQ"
      : (opcode == Opcode::WR_REQ) ? "WR_REQ"
      : (opcode == Opcode::RD_RSP) ? "RD_RSP"
      : "WR_ACK";
    }
    inline std::string payloadTypeName(Payload payloadType) {return
        (payloadType == Payload::A_BLOCK) ? "A_BLOCK"
      : (payloadType == Payload::B_BLOCK) ? "B_BLOCK"
      : "C_TILE";
    }
    using payloadByteCnt_t = uint64_t;  // Changing this affects header structure
    struct MsgHeader {
        Opcode           opcode;
        Payload          payloadType;
        tileRowCol_t     tileRow;
        tileRowCol_t     tileCol;
        uint32_t         align8BytesGap;    // Keep payloadByteCnt 8-byte aligned
        payloadByteCnt_t payloadByteCnt;
        uint64_t         padding;           // Pads the header to snugly fit flits
    };
    static_assert(sizeof(MsgHeader) % FLIT_SIZE == 0,
                  "Size of message header is not divisible by flit size");
    constexpr payloadByteCnt_t getExpectedPayloadByteCnt(Payload payloadType) {return
        (payloadType == Payload::A_BLOCK) ? (M / ROW_BLK_CNT) * K * sizeof(element_t)
      : (payloadType == Payload::B_BLOCK) ? K * (N / COL_BLK_CNT) * sizeof(element_t)
      : (M / ROW_BLK_CNT) * (N / COL_BLK_CNT) * sizeof(element_t);
    }
}
