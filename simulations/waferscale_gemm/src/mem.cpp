#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>
#include "logging.h"
#include "comms_protocol.h"
#include "pipe_comm.h"
#include "sync_protocol.h"

struct ReadRequest {
    int                    asicId;
    gemmWS::Payload        block;
    InterChiplet::TimeType arrival;     // Cycle the request reaches the memory
};

// @brief Receives every RD_REQ this memory is responsible for
// @param memId    (int)                  Index into MEM_NODES
// @param pipes    (PipeComm&)            Named pipe handles
// @param requests (vector<ReadRequest>&, output) Requests in receive order
// @return         (int)                  0 on success, 1 on failure
int collectRequests(int memId, InterChiplet::PipeComm& pipes,
                    std::vector<ReadRequest>& requests) {
    using namespace gemmWS;
    using InterChiplet::TimeType;
    const nodeId_t memNode = MEM_NODES[memId];

    for (int asicId = 0; asicId < ASIC_CNT; ++asicId) {
        for (Payload block : {Payload::A_BLOCK, Payload::B_BLOCK}) {
            if (getMemId(asicId, block) != memId) continue;
            const nodeId_t asicNode = ASIC_NODES[asicId];

            std::string pipeName = InterChiplet::receiveSync(asicNode, 0, memNode, 0);
            MsgHeader header;
            int got = pipes.read_data(pipeName.c_str(), &header, sizeof(header));
            if (got != static_cast<int>(sizeof(header))
                || header.opcode != Opcode::RD_REQ
                || header.payloadType != block
                || header.tileRow != getTileRow(asicId)
                || header.tileCol != getTileCol(asicId)
                || header.payloadByteCnt != 0) {
                SPDLOG_ERROR("MEM {}: bad RD_REQ from ASIC {} for {}",
                             memId, asicId, payloadTypeName(block));
                return 1;
            }

            // dst_cycle = 0: the memory is always listening, so the SYNC
            // cycle is simply src_cycle + lat_1, the request's arrival time.
            TimeType arrival = InterChiplet::readSync(
                0, asicNode, 0, memNode, 0, sizeof(header), 0);
            if (arrival == static_cast<TimeType>(-1)) return 1;
            requests.push_back({asicId, block, arrival});
        }
    }
    return 0;
}

// @brief Replies to every request in arrival order, modelling one read port
// @param memId         (int)                  Index into MEM_NODES
// @param readLatency   (TimeType)             Cycles from read start to data out
// @param bytesPerCycle (double)               Read bandwidth of the port
// @param requests      (vector<ReadRequest>&) Requests from collectRequests()
// @param pipes         (PipeComm&)            Named pipe handles
// @return              (int)                  0 on success, 1 on failure
int serveRequests(int memId, InterChiplet::TimeType readLatency,
                  double bytesPerCycle, std::vector<ReadRequest>& requests,
                  InterChiplet::PipeComm& pipes) {
    using namespace gemmWS;
    using InterChiplet::TimeType;
    const nodeId_t memNode = MEM_NODES[memId];

    // Stable: on equal arrival, keep receive order so each ASIC gets A before B
    std::stable_sort(requests.begin(), requests.end(),
                     [](const ReadRequest& a, const ReadRequest& b) {
                         return a.arrival < b.arrival; });

    TimeType portFree = 0;
    for (const ReadRequest& req : requests) {
        const nodeId_t asicNode = ASIC_NODES[req.asicId];
        std::vector<element_t> data = makeBlock(req.asicId, req.block);
        MsgHeader header{Opcode::RD_RSP, req.block,
                         getTileRow(req.asicId), getTileCol(req.asicId), 0,
                         getExpectedPayloadByteCnt(req.block), 0};
        const int payloadByteCnt = static_cast<int>(header.payloadByteCnt);

        // One read port: latency is pipelined, bandwidth is not
        TimeType begin = std::max(req.arrival, portFree);
        portFree = begin + static_cast<TimeType>(
                       std::ceil(payloadByteCnt / bytesPerCycle));
        TimeType sendCycle = begin + readLatency;

        std::string pipeName = InterChiplet::sendSync(memNode, 0, asicNode, 0);
        if (pipes.write_data(pipeName.c_str(), &header, sizeof(header))
                != static_cast<int>(sizeof(header))
            || pipes.write_data(pipeName.c_str(), data.data(), payloadByteCnt)
                != payloadByteCnt) {
            SPDLOG_ERROR("MEM {}: truncated RD_RSP to ASIC {} for {}",
                         memId, req.asicId, payloadTypeName(req.block));
            return 1;
        }
        TimeType done = InterChiplet::writeSync(
            sendCycle, memNode, 0, asicNode, 0,
            static_cast<int>(sizeof(header)) + payloadByteCnt, 0);
        if (done == static_cast<TimeType>(-1)) return 1;

        SPDLOG_INFO("MEM {}: {} to ASIC {}, arrival {}, begin {}, sent {}, done {}",
                    memId, payloadTypeName(req.block), req.asicId,
                    req.arrival, begin, sendCycle, done);
    }
    return 0;
}

// @param 1 Memory id (index into MEM_NODES)
// @param 2 Read latency (unit: memory cycle)
// @param 3 Read bandwidth (unit: byte per memory cycle)
int main(int argc, char **argv) {
    initLogging("mem");
    using namespace gemmWS;

    if (argc != 4) {
        SPDLOG_ERROR("Require <mem id> <read latency> <read bytes per cycle>");
        return 2;
    }
    const int    memId         = std::atoi(argv[1]);
    const int    readLatency   = std::atoi(argv[2]);
    const double bytesPerCycle = std::atof(argv[3]);
    if (memId < 0 || memId >= MEM_CNT || readLatency < 0 || bytesPerCycle <= 0) {
        SPDLOG_ERROR("Bad arguments: mem id {}, read latency {}, bytes/cycle {}",
                     memId, readLatency, bytesPerCycle);
        return 2;
    }

    InterChiplet::PipeComm pipes;
    std::vector<ReadRequest> requests;
    if (collectRequests(memId, pipes, requests) != 0) return 1;
    if (serveRequests(memId, readLatency, bytesPerCycle, requests, pipes) != 0) return 1;

    spdlog::shutdown();
    return 0;
}
