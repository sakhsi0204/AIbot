#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <vector>
#include <map>
#include <random>
#include <memory>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <limits>
#include <unordered_set>
#include <set>
#include <unordered_map>
#include <array>
#include <queue>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <ctime>
#include <map>
#include <cstdint>
// #include "ascii_board_loader.hpp"
namespace py = pybind11;
using namespace std;

// Global verbose flag - set to false to disable all debug printing
static const bool verbose = false;

long long cache_hit = 0;
long long cache_miss = 0;
double cache_hit_rate = 0.0;
/*
=========================================================
 ALPHA-BETA PRUNING STUDENT AGENT FOR STONES & RIVERS GAME
------------------------------------------------------------
 This implementation uses Alpha-Beta pruning with cutoff search
 and adaptive evaluation function to intelligently choose moves
 in the Stones & Rivers game.
 
 The Python game engine passes the BOARD state into C++.
 Each board cell is represented as a dictionary in Python:
    {
        "owner": "circle" | "square",          
        "side": "stone" | "river",             
        "orientation": "horizontal" | "vertical"  
    }
=========================================================
*/

// ---- Game Constants ----
const int WIN_COUNT = 4;
const int DEFAULT_SEARCH_DEPTH = 3;
const double TIME_SAFETY_MARGIN = 0.1; // Reserve 10% of remaining time
const double LEARNING_RATE = 0.001; // Reduced learning rate to prevent weight explosion
const double MAX_WEIGHT = 200.0;   // Clamp weights for stability
const double MIN_WEIGHT = -200.0;  // Clamp weights for stability
int min_bfs_depth = 5;
// Forward declarations
class FeatureCalculator;

// 13x12 Board Gradient Values
vector<vector<double>> gradients13 = {
    {   0,    1,    1,    1,     1,     1,     1,     1,    1,    1,    1,   0 },  // Row 0
    {   0,   12,   24,   24,    24,    25,    25,    24,   24,   24,   12,   0 },  // Row 1
    {   0,   13,   24,   50, 10000, 10000, 10000, 10000,   50,   24,   13,   0 },  // Row 2 (Circle score)
    {   0, 12.8,   24,   50,    50,    50,    50,    50,   50,   24, 12.8,   0 },  // Row 3
    {   0,   10,   11,   12,    13,    13,    13,    13,   12,   11,   10,   0 },  // Row 4
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 5
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 6
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 7
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 8
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 9
    {   0,  0.5,  0.5,  0.5,     0,     0,     0,     0,  0.5,  0.5,  0.5,   0 },  // Row 10 (Square score)
    {   0,    0,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,    0,   0 },  // Row 11
    {   0,    0,    0,    0,     0,     0,     0,     0,    0,    0,    0,   0 }   // Row 12
};

// 15x14 Board Gradient Values
vector<vector<double>> gradients15 = {
    {   0,    1,    1,    1,     1,     1,     1,     1,     1,    1,    1,    1,    1,   0 },  // Row 0
    {   0,   12,   24,   24,    24,    25,    25,    25,    24,   24,   24,   12,   12,   0 },  // Row 1
    {   0,   13,   24,   50, 10000, 10000, 10000, 10000, 10000,   50,   24,   13,   13,   0 },  // Row 2 (Circle score)
    {   0, 12.8,   24,   50,    50,    50,    50,    50,    50,   50,   24, 12.8, 12.8,   0 },  // Row 3
    {   0,   10,   11,   12,    13,    13,    13,    13,    13,   12,   11,   10,   10,   0 },  // Row 4
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 5
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 6
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 7
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 8
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 9
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 10
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 11
    {   0,  0.5,  0.5,  0.5,     0,     0,     0,     0,     0,  0.5,  0.5,  0.5,  0.5,   0 },  // Row 12 (Square score)
    {   0,    0,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,    0,    0,   0 },  // Row 13
    {   0,    0,    0,    0,     0,     0,     0,     0,     0,    0,    0,    0,    0,   0 }   // Row 14
};



// 17x16 Board Gradient Values
vector<vector<double>> gradients17 = {
    {   0,    1,    1,    1,     1,     1,     1,     1,     1,     1,     1,     1,    1,    1,    1,   0 },  // Row 0
    {   0,   12,   12,   24,    24,    24,    25,    25,    25,    25,    24,    24,   24,   12,   12,   0 },  // Row 1
    {   0,   13,   13,   24,    50, 10000, 10000, 10000, 10000, 10000, 10000,    50,   24,   13,   13,   0 },  // Row 2 (Circle score)
    {   0, 12.8, 12.8,   24,    50,    50,    50,    50,    50,    50,    50,    50,   24, 12.8, 12.8,   0 },  // Row 3
    {   0,   10,   10,   11,    12,    13,    13,    13,    13,    13,    13,    12,   11,   10,   10,   0 },  // Row 4
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 5
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 6
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 7
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 8
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 9
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 10
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 10
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 11
    {   0,  0.5,  0.5,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 12
    {   0,  0.5,  0.5,  0.5,   0.5,     0,     0,     0,     0,     0,     0,   0.5,  0.5,  0.5,  0.5,   0 },  // Row 13 (Square score)
    {   0,    0,    0,  0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,   0.5,  0.5,    0,    0,   0 },  // Row 14
    {   0,    0,    0,    0,     0,     0,     0,     0,     0,     0,     0,     0,    0,    0,    0,   0 }   // Row 15
};

                                    
vector<double> gradients13_col = {1,1.5,3,3.5,2,2,2,2,3.5,3,1.5,1};
vector<double> gradients15_col = {1,1.5,3,3.5,2,2,2,2,2,3.5,3,1.5,1,1};
vector<double> gradients17_col = {1,1,1.5,3,3.5,2,2,2,2,2,2,3.5,3,1.5,1,1};
    

// ---- Move struct ----
struct Move {
    std::string action;
    std::vector<int> from;
    std::vector<int> to;
    std::vector<int> pushed_to;
    std::string orientation;
    
    Move() = default;
    Move(std::string a, std::vector<int> f, std::vector<int> t, 
         std::vector<int> pt = {}, std::string o = "") 
        : action(a), from(f), to(t), pushed_to(pt), orientation(o) {}
};

// ---- FastBoard representation ----
enum class Owner : uint8_t { None, Circle, Square };
enum class Side : uint8_t { Empty, Stone, River };
enum class Orientation : uint8_t { None, Horizontal, Vertical };

namespace CellCodec {
    inline Owner ownerFromString(const std::string& value) {
        if (value == "circle") return Owner::Circle;
        if (value == "square") return Owner::Square;
        return Owner::None;
    }

    inline Side sideFromString(const std::string& value) {
        if (value == "stone") return Side::Stone;
        if (value == "river") return Side::River;
        return Side::Empty;
    }

    inline Orientation orientationFromString(const std::string& value) {
        if (value == "horizontal") return Orientation::Horizontal;
        if (value == "vertical") return Orientation::Vertical;
        return Orientation::None;
    }

    inline const std::string& ownerToString(Owner owner) {
        static const std::string circle = "circle";
        static const std::string square = "square";
        static const std::string none = "";
        switch (owner) {
            case Owner::Circle: return circle;
            case Owner::Square: return square;
            default: return none;
        }
    }

    inline const std::string& sideToString(Side side) {
        static const std::string stone = "stone";
        static const std::string river = "river";
        static const std::string empty = "";
        switch (side) {
            case Side::Stone: return stone;
            case Side::River: return river;
            default: return empty;
        }
    }

    inline const std::string& orientationToString(Orientation orientation) {
        static const std::string horizontal = "horizontal";
        static const std::string vertical = "vertical";
        static const std::string none = "";
        switch (orientation) {
            case Orientation::Horizontal: return horizontal;
            case Orientation::Vertical: return vertical;
            default: return none;
        }
    }

    inline Owner ownerFromPlayer(const std::string& player) {
        return ownerFromString(player);
    }

    inline Owner opponent(Owner owner) {
        if (owner == Owner::Circle) return Owner::Square;
        if (owner == Owner::Square) return Owner::Circle;
        return Owner::None;
    }
}

struct Cell {
    Owner owner = Owner::None;
    Side side = Side::Empty;
    Orientation orientation = Orientation::None;

    bool empty() const { return owner == Owner::None; }
    void clear() {
        owner = Owner::None;
        side = Side::Empty;
        orientation = Orientation::None;
    }

    const std::string& at(const std::string& key) const {
        if (key == "owner") return CellCodec::ownerToString(owner);
        if (key == "side") return CellCodec::sideToString(side);
        if (key == "orientation") return CellCodec::orientationToString(orientation);
        static const std::string empty = "";
        return empty;
    }

    size_t count(const std::string& key) const {
        if (key == "owner") return owner == Owner::None ? 0 : 1;
        if (key == "side") return side == Side::Empty ? 0 : 1;
        if (key == "orientation") return orientation == Orientation::None ? 0 : 1;
        return 0;
    }

    void set(const std::string& key, const std::string& value) {
        if (key == "owner") {
            owner = CellCodec::ownerFromString(value);
        } else if (key == "side") {
            side = CellCodec::sideFromString(value);
        } else if (key == "orientation") {
            orientation = CellCodec::orientationFromString(value);
        }
    }
};

using FastBoard = std::vector<std::vector<Cell>>;
using PyCell = std::map<std::string, std::string>;
using PyBoard = std::vector<std::vector<PyCell>>;

// // Template specialization for board_io loader
// namespace board_io {
//     template<>
//     inline Cell make_cell_from_symbol<Cell>(
//         char symbol,
//         const std::string& upper_owner,
//         const std::string& lower_owner) {
        
//         char normalized = static_cast<char>(std::toupper(static_cast<unsigned char>(symbol)));
//         bool treat_as_upper = std::isupper(static_cast<unsigned char>(symbol));

//         Cell cell;
//         switch (normalized) {
//             case 'E':
//                 // Empty cell - already initialized to defaults
//                 break;
//             case 'S':
//                 cell.owner = treat_as_upper ? CellCodec::ownerFromString(upper_owner) 
//                                             : CellCodec::ownerFromString(lower_owner);
//                 cell.side = Side::Stone;
//                 break;
//             case 'H':
//             case 'V':
//                 cell.owner = treat_as_upper ? CellCodec::ownerFromString(upper_owner) 
//                                             : CellCodec::ownerFromString(lower_owner);
//                 cell.side = Side::River;
//                 cell.orientation = (normalized == 'H') ? Orientation::Horizontal 
//                                                        : Orientation::Vertical;
//                 break;
//             default:
//                 throw std::runtime_error("Unsupported grid symbol: " + std::string(1, symbol));
//         }
//         return cell;
//     }
// }

static FastBoard convertToFastBoard(const PyBoard& py_board) {
    FastBoard fast_board(py_board.size());
    for (size_t r = 0; r < py_board.size(); ++r) {
        fast_board[r].resize(py_board[r].size());
        for (size_t c = 0; c < py_board[r].size(); ++c) {
            const auto& py_cell = py_board[r][c];
            Cell cell;
            if (!py_cell.empty()) {
                auto it_owner = py_cell.find("owner");
                if (it_owner != py_cell.end()) {
                    cell.owner = CellCodec::ownerFromString(it_owner->second);
                }
                auto it_side = py_cell.find("side");
                if (it_side != py_cell.end()) {
                    cell.side = CellCodec::sideFromString(it_side->second);
                }
                auto it_ori = py_cell.find("orientation");
                if (it_ori != py_cell.end()) {
                    cell.orientation = CellCodec::orientationFromString(it_ori->second);
                }
            }
            fast_board[r][c] = cell;
        }
    }
    return fast_board;
}

struct UndoRecord {
    bool has_from = false;
    bool has_to = false;
    bool has_push = false;
    int from_r = -1;
    int from_c = -1;
    int to_r = -1;
    int to_c = -1;
    int push_r = -1;
    int push_c = -1;
    Cell prev_from;
    Cell prev_to;
    Cell prev_push;

    void reset() {
        has_from = has_to = has_push = false;
        from_r = from_c = to_r = to_c = push_r = push_c = -1;
        prev_from.clear();
        prev_to.clear();
        prev_push.clear();
    }

    void captureFrom(int r, int c, const Cell& cell) {
        has_from = true;
        from_r = r;
        from_c = c;
        prev_from = cell;
    }

    void captureTo(int r, int c, const Cell& cell) {
        has_to = true;
        to_r = r;
        to_c = c;
        prev_to = cell;
    }

    void capturePush(int r, int c, const Cell& cell) {
        has_push = true;
        push_r = r;
        push_c = c;
        prev_push = cell;
    }
};

// ---- Game state utilities ----
class GameUtils {
public:
    // Safe access helpers to prevent segfaults
    static std::string safeGet(const Cell& cell, const std::string& key, const std::string& defaultValue = "") {
        if (key == "owner") {
            return cell.owner == Owner::None ? defaultValue : CellCodec::ownerToString(cell.owner);
        } else if (key == "side") {
            return cell.side == Side::Empty ? defaultValue : CellCodec::sideToString(cell.side);
        } else if (key == "orientation") {
            return cell.orientation == Orientation::None ? defaultValue : CellCodec::orientationToString(cell.orientation);
        }
        return defaultValue;
    }
    
    static bool hasOwner(const Cell& cell, const std::string& owner) {
        return !cell.empty() && owner == CellCodec::ownerToString(cell.owner);
    }
    
    static bool hasSide(const Cell& cell, const std::string& side) {
        return !cell.empty() && side == CellCodec::sideToString(cell.side);
    }
    
    static bool inBounds(int x, int y, int rows, int cols) {
        return x >= 0 && x < cols && y >= 0 && y < rows;
    }
    // Helper to check if column is in scoring band
    static inline bool isScoreCol(int x, const std::vector<int>& score_cols) {
        return std::find(score_cols.begin(), score_cols.end(), x) != score_cols.end();
    }
    
    // FastBoard-size agnostic helpers
    static inline int maxRowDist(int rows) { return std::max(1, rows - 1); }
    static inline int maxColDist(int cols) { return std::max(1, cols - 1); }
    static inline int maxManhattan(int rows, int cols) { return maxRowDist(rows) + maxColDist(cols); }
    static inline double safeDiv(double a, double b) { return b > 0.0 ? a / b : 0.0; }

    
    static int topScoreRow() { return 2; }
    static int bottomScoreRow(int rows) { return rows - 3; }
    
    static bool isOpponentScoreCell(int x, int y, const std::string& player, 
                                  int rows, int cols, const std::vector<int>& score_cols) {
        if (player == "circle") {
            return (y == bottomScoreRow(rows)) && 
                   (std::find(score_cols.begin(), score_cols.end(), x) != score_cols.end());
        } else {
            return (y == topScoreRow()) && 
                   (std::find(score_cols.begin(), score_cols.end(), x) != score_cols.end());
        }
    }
    
    static bool isOwnScoreCell(int x, int y, const std::string& player, 
                              int rows, int cols, const std::vector<int>& score_cols) {
        std::string opponent = (player == "circle") ? "square" : "circle";
        return isOpponentScoreCell(x, y, opponent, rows, cols, score_cols);
    }
    
    static std::string getOpponent(const std::string& player) {
        return (player == "circle") ? "square" : "circle";
    }
    
    static FastBoard copyBoard(const FastBoard& board) {
        FastBoard copy = board;
        return copy;
    }
    
    static double countWinningPieces(const FastBoard& board, const std::string& player,
                                 int rows, int cols, const std::vector<int>& score_cols) {
        double count = 0;
        int score_row = (player == "circle") ? topScoreRow() : bottomScoreRow(rows);
        
        for (int x : score_cols) {
            if (inBounds(x, score_row, rows, cols)) {
                const auto& cell = board[score_row][x];
                if (hasOwner(cell, player) && hasSide(cell, "stone")) {
                    count+=2;
                }else if(hasOwner(cell, player) && hasSide(cell, "river")) {
                    count+=1.5;
                }
                // // Dynamic central-slot bonus
                // if (hasOwner(cell, player)) {
                //     int n = static_cast<int>(score_cols.size());
                //     int midL = score_cols[(n-1)/2];
                //     int midR = score_cols[n/2];
                //     if (x == midL || x == midR) {
                //         count += hasSide(cell, "stone") ? 0.2 : 0.2;
                //     }
                // }
            }
        }
        return count;
    }
    
    static bool isWinningState(const FastBoard& board, const std::string& player,
                              int rows, int cols, const std::vector<int>& score_cols) {
         int count = 0;
        int score_row = (player == "circle") ? topScoreRow() : bottomScoreRow(rows);
        
        for (int x : score_cols) {
            if (inBounds(x, score_row, rows, cols)) {
                const auto& cell = board[score_row][x];
                if (hasOwner(cell, player) && hasSide(cell, "stone")) {
                    count++;
                }
            }
        }
        return count >= static_cast<int>(score_cols.size());
    }
    
    static bool isTerminalState(const FastBoard& board, int rows, int cols, 
                               const std::vector<int>& score_cols) {
        return isWinningState(board, "circle", rows, cols, score_cols) ||
               isWinningState(board, "square", rows, cols, score_cols);
    }
};

// ---- Distance BFS Utils ----
class DistanceBFSUtils {

   
private:
    static std::vector<std::pair<int, int>> generateReachablePositions(
        const FastBoard& board, int from_row, int from_col, int rows, int cols) {
        
        std::vector<std::pair<int, int>> positions;
        
        // Regular adjacent moves (4 directions for square grid)
        std::vector<std::pair<int, int>> directions = {
            {-1, 0}, {1, 0},   // Up, Down
            {0, -1}, {0, 1}    // Left, Right  
        };
        
        // Add regular adjacent positions
        for (auto [dr, dc] : directions) {
            int new_row = from_row + dr;
            int new_col = from_col + dc;
            
            if (new_row >= 0 && new_row < rows && new_col >= 0 && new_col < cols) {
                positions.push_back({new_row, new_col});
            }
        }
        
        // Add river-based movement if current position has a river
        const auto& current_cell = board[from_row][from_col];
        if (!current_cell.empty() && current_cell.count("side") && current_cell.at("side") == "river") {
            // Use BFS to find all river-reachable positions
            std::set<std::pair<int, int>> river_reachable;
            std::queue<std::pair<int, int>> river_queue;
            std::set<std::pair<int, int>> visited;
            
            river_queue.push({from_row, from_col});
            visited.insert({from_row, from_col});
            
            while (!river_queue.empty()) {
                auto [curr_row, curr_col] = river_queue.front();
                river_queue.pop();
                
                // Check all adjacent positions for rivers
                for (auto [dr, dc] : directions) {
                    int adj_row = curr_row + dr;
                    int adj_col = curr_col + dc;
                    
                    if (adj_row >= 0 && adj_row < rows && adj_col >= 0 && adj_col < cols &&
                        visited.find({adj_row, adj_col}) == visited.end()) {
                        
                        const auto& adj_cell = board[adj_row][adj_col];
                        
                        // If adjacent cell is also a river, continue BFS
                        if (!adj_cell.empty() && adj_cell.count("side") && adj_cell.at("side") == "river") {
                            river_queue.push({adj_row, adj_col});
                            visited.insert({adj_row, adj_col});
                        } else if (adj_cell.empty()) {
                            // Can move to empty adjacent cells from any river in the network
                            river_reachable.insert({adj_row, adj_col});
                        }
                    }
                }
            }
            
            // Add all river-reachable positions
            for (const auto& pos : river_reachable) {
                positions.push_back(pos);
            }
        }
        
        return positions;
    }
};

// ---- River Flow Utilities ----
class RiverFlowUtils {
public:
    

    // Timing statistics for getRiverFlowDestinations
    static inline long long total_river_flow_time = 0;
    static inline long long river_flow_call_count = 0;
    
    // Pre-allocated buffers to avoid repeated allocations (thread_local for thread safety)
    static inline thread_local std::vector<bool> visited_grid;
    static inline thread_local std::vector<std::pair<int, int>> queue_buffer;
    static inline thread_local std::vector<std::pair<int, int>> dest_buffer;
    
    static std::vector<std::pair<int, int>> getRiverFlowDestinations(
        const FastBoard& board, int rx, int ry, int sx, int sy, const std::string& player,
        int rows, int cols, const std::vector<int>& score_cols, bool river_push = false) {
        
        auto start_time = std::chrono::high_resolution_clock::now();
        
        // Use pre-allocated buffers instead of creating new containers
        const int grid_size = rows * cols;
        if (visited_grid.size() < grid_size) {
            visited_grid.resize(grid_size);
        }
        std::fill(visited_grid.begin(), visited_grid.begin() + grid_size, false);
        
        dest_buffer.clear();
        queue_buffer.clear();
        queue_buffer.reserve(grid_size / 4); // Pre-allocate reasonable capacity
        
        int queue_head = 0;
        
        // Lambda to convert (x,y) to flat index for visited array
        auto to_index = [cols](int x, int y) { return y * cols + x; };
        
        if (!river_push) {
            queue_buffer.push_back({rx, ry});
            
            while (queue_head < queue_buffer.size()) {
                auto [x, y] = queue_buffer[queue_head++];
                
                int idx = to_index(x, y);
                if (visited_grid[idx] || x < 0 || x >= cols || y < 0 || y >= rows) continue;
                visited_grid[idx] = true;
                
                const Cell& cell = board[y][x];
                
                if (cell.empty()) {
                    if (GameUtils::isOpponentScoreCell(x, y, player, rows, cols, score_cols)) {
                        continue;
                    }
                    dest_buffer.push_back({x, y});
                    continue;
                }
                
                // Cache the lookup results to avoid repeated map access
                if (cell.side != Side::River) {
                    continue;
                }
                
                // Get orientation once
                if (cell.orientation == Orientation::None) continue;
                bool is_horizontal = (cell.orientation == Orientation::Horizontal);
                
                // Use array instead of vector for directions (stack allocated)
                std::pair<int, int> dirs[2];
                if (is_horizontal) {
                    dirs[0] = {1, 0};
                    dirs[1] = {-1, 0};
                } else {
                    dirs[0] = {0, 1};
                    dirs[1] = {0, -1};
                }
                
                for (int d = 0; d < 2; ++d) {
                    int dx = dirs[d].first;
                    int dy = dirs[d].second;
                    int nx = x + dx, ny = y + dy;
                    
                    while (nx >= 0 && nx < cols && ny >= 0 && ny < rows) {
                        if (GameUtils::isOpponentScoreCell(nx, ny, player, rows, cols, score_cols)) {
                            break;
                        }
                        
                        const Cell& next_cell = board[ny][nx];
                        
                        if (next_cell.empty()) {
                            dest_buffer.push_back({nx, ny});
                            nx += dx; ny += dy;
                            continue;
                        }
                        
                        if (nx == sx && ny == sy) {
                            nx += dx; ny += dy;
                            continue;
                        }
                        
                        if (next_cell.side == Side::River) {
                            queue_buffer.push_back({nx, ny});
                            break;
                        }
                        break;
                    }
                }
            }
        } else {
            // Similar optimization for river_push case
            const Cell& root_cell = board[ry][rx];
            if (root_cell.orientation == Orientation::None) {
                auto end_time = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
                total_river_flow_time += duration;
                river_flow_call_count++;
                return {};
            }
            
            bool initial_horizontal = (root_cell.orientation == Orientation::Horizontal);
            
            const Cell& pushed_cell = board[sy][sx];
            if (pushed_cell.owner == Owner::None) {
                auto end_time = std::chrono::high_resolution_clock::now();
                auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
                total_river_flow_time += duration;
                river_flow_call_count++;
                return {};
            }
            const std::string& pushed_player = CellCodec::ownerToString(pushed_cell.owner);
            
            queue_buffer.push_back({sx, sy});
            
            while (queue_head < queue_buffer.size()) {
                auto [x, y] = queue_buffer[queue_head++];
                
                int idx = to_index(x, y);
                if (visited_grid[idx] || x < 0 || x >= cols || y < 0 || y >= rows) continue;
                visited_grid[idx] = true;
                
                const Cell& cell = board[y][x];
                
                if (cell.empty()) {
                    if (GameUtils::isOpponentScoreCell(x, y, pushed_player, rows, cols, score_cols)) {
                        continue;
                    }
                    dest_buffer.push_back({x, y});
                    continue;
                }
                
                if (cell.side == Side::Empty) continue;
                
                if (cell.side != Side::River && !(y == sy && x == sx)) {
                    continue;
                }
                
                bool is_horizontal;
                if (x == sx && y == sy) {
                    is_horizontal = initial_horizontal;
                } else {
                    if (cell.orientation == Orientation::None) continue;
                    is_horizontal = (cell.orientation == Orientation::Horizontal);
                }
                
                std::pair<int, int> dirs[2];
                if (is_horizontal) {
                    dirs[0] = {1, 0};
                    dirs[1] = {-1, 0};
                } else {
                    dirs[0] = {0, 1};
                    dirs[1] = {0, -1};
                }
                
                for (int d = 0; d < 2; ++d) {
                    int dx = dirs[d].first;
                    int dy = dirs[d].second;
                    int nx = x + dx, ny = y + dy;
                    
                    while (nx >= 0 && nx < cols && ny >= 0 && ny < rows) {
                        if (GameUtils::isOpponentScoreCell(nx, ny, pushed_player, rows, cols, score_cols)) {
                            break;
                        }
                        
                        const Cell& next_cell = board[ny][nx];
                        
                        if (next_cell.empty()) {
                            dest_buffer.push_back({nx, ny});
                            nx += dx; ny += dy;
                            continue;
                        }
                        
                        if (next_cell.side == Side::River) {
                            queue_buffer.push_back({nx, ny});
                            break;
                        }
                        break;
                    }
                }
            }
        }
        
        // Remove duplicates efficiently using the visited array
        std::vector<std::pair<int, int>> result;
        result.reserve(dest_buffer.size());
        visited_grid.assign(grid_size, false); // Reuse for duplicate detection
        
        for (const auto& dest : dest_buffer) {
            int idx = to_index(dest.first, dest.second);
            if (!visited_grid[idx]) {
                visited_grid[idx] = true;
                result.push_back(dest);
            }
        }
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
        total_river_flow_time += duration;
        river_flow_call_count++;
        
        if (river_flow_call_count % 1000 == 0) {
            double avg_time = static_cast<double>(total_river_flow_time) / river_flow_call_count;
            if (verbose) {
                cout << "=== getRiverFlowDestinations Stats ===" << endl;
                cout << "Total calls: " << river_flow_call_count << endl;
                cout << "Average time per call: " << std::fixed << std::setprecision(2) << avg_time << " μs" << endl;
                cout << "Total time spent: " << std::fixed << std::setprecision(2) << (total_river_flow_time / 1000.0) << " ms" << endl;
                cout << "=======================================" << endl;
            }
        }
        
        return result;
    }

    static std::vector<std::pair<int, int>> computeValidTargets(
        const FastBoard& board, int sx, int sy, const std::string& player,
        int rows, int cols, const std::vector<int>& score_cols) {
        
        if (!GameUtils::inBounds(sx, sy, rows, cols)) {
            return {};
        }
        
        const auto& piece = board[sy][sx];
        if (piece.empty() || piece.at("owner") != player) {
            return {};
        }
        
        std::vector<std::pair<int, int>> targets;
        std::vector<std::pair<int, int>> dirs = {{1,0}, {-1,0}, {0,1}, {0,-1}};
        
        for (auto [dx, dy] : dirs) {
            int tx = sx + dx, ty = sy + dy;
            if (!GameUtils::inBounds(tx, ty, rows, cols)) continue;
            
            // Block entering opponent score cell
            if (GameUtils::isOpponentScoreCell(tx, ty, player, rows, cols, score_cols)) {
                continue;
            }
            
            const auto& target = board[ty][tx];
            if (target.empty()) {
                targets.push_back({tx, ty});
            } else if (GameUtils::hasSide(target, "river")) {
                // Stone can use river flow
                auto flow_destinations = getRiverFlowDestinations(
                    board, tx, ty, sx, sy, player, rows, cols, score_cols);
                for (auto dest : flow_destinations) {
                    targets.push_back(dest);
                }
            } else {
                // Potential push - check if pushed piece can be moved
                int px = tx + dx, py = ty + dy;
                if (GameUtils::inBounds(px, py, rows, cols) && 
                    board[py][px].empty() &&
                    !GameUtils::isOpponentScoreCell(px, py, target.at("owner"), rows, cols, score_cols)) {
                    targets.push_back({tx, ty}); // Can push to this position
                }
            }
        }
        
        return targets;
    }
};

// ---- Move Generator ----
class MoveGenerator {
private:
    static std::vector<std::pair<int, int>> directions;
    
public:
    static std::vector<Move> generateAllMoves(const FastBoard& board, const std::string& player,
                                             int rows, int cols, const std::vector<int>& score_cols) {
        // Track river flow time within this move generation
        long long river_flow_time_before = RiverFlowUtils::total_river_flow_time;
        long long river_flow_calls_before = RiverFlowUtils::river_flow_call_count;
        
        std::vector<Move> moves;
        std::vector<std::pair<int, int>> dirs = {{1,0}, {-1,0}, {0,1}, {0,-1}};
        for (int y = 0; y < rows; y++) {
            for (int x = 0; x < cols; x++) {
                const auto& cell = board[y][x];
                if (!GameUtils::hasOwner(cell, player)) continue;
                std::string side_type = GameUtils::safeGet(cell, "side");
                
                if (side_type == "stone") {
                    // Stone moves - comprehensive implementation matching gameEngine.py
                    for (auto [dx, dy] : dirs) {
                        int tx = x + dx, ty = y + dy;
                        if (!GameUtils::inBounds(tx, ty, rows, cols)) continue;
                        if (GameUtils::isOpponentScoreCell(tx, ty, player, rows, cols, score_cols)) continue;
                        
                        const auto& target = board[ty][tx];
                        if (target.empty()) {
                            // Simple move
                            moves.emplace_back("move", std::vector<int>{y, x}, std::vector<int>{ty, tx});
                        } else if (target.at("side") == "river") {
                            // Stone using river flow - get all possible destinations
                            auto flow_destinations = RiverFlowUtils::getRiverFlowDestinations(
                                board, tx, ty, x, y, player, rows, cols, score_cols);
                            for (auto [fx, fy] : flow_destinations) {
                                moves.emplace_back("move", std::vector<int>{y, x}, std::vector<int>{fy, fx});
                            }
                        } else if (target.at("side") == "stone") {
                            // Push move - check if target can be pushed
                            int px = tx + dx, py = ty + dy;
                            string pushed_owner = target.at("owner");
                            if (GameUtils::inBounds(px, py, rows, cols) && 
                                board[py][px].empty() &&
                                !GameUtils::isOpponentScoreCell(px, py, pushed_owner, rows, cols, score_cols)) {
                                moves.emplace_back("push", std::vector<int>{y, x}, 
                                                 std::vector<int>{ty, tx}, std::vector<int>{py, px});
                            }
                        } 
                    }
                    
                    // Stone flip moves (stone to river)
                    for (const std::string& orientation : {"horizontal", "vertical"}) {
                        moves.emplace_back("flip", std::vector<int>{y, x}, std::vector<int>{y, x}, 
                                         std::vector<int>{}, orientation);
                    }
                    
                } else { // river
                    // River moves
                    
                    // 1. River can move to adjacent empty cells
                    for (auto [dx, dy] : dirs) {
                        int tx = x + dx, ty = y + dy;
                        if (!GameUtils::inBounds(tx, ty, rows, cols)) continue;
                        if (GameUtils::isOpponentScoreCell(tx, ty, player, rows, cols, score_cols)) continue;
                        
                        const auto& target = board[ty][tx];
                        if (target.empty()) {
                            // Simple river move to empty cell
                            moves.emplace_back("move", std::vector<int>{y, x}, std::vector<int>{ty, tx});
                        }
                    }
                    
                    // 2. River can move through other rivers via river flow
                    for (auto [dx, dy] : dirs) {
                        int tx = x + dx, ty = y + dy;
                        if (!GameUtils::inBounds(tx, ty, rows, cols)) continue;
                        if (GameUtils::isOpponentScoreCell(tx, ty, player, rows, cols, score_cols)) continue;
                        
                        const auto& target = board[ty][tx];
                        if (!target.empty() && target.at("side") == "river") {
                            // River can move through river flow - get all possible destinations
                            auto flow_destinations = RiverFlowUtils::getRiverFlowDestinations(
                                board, tx, ty, x, y, player, rows, cols, score_cols);
                            for (auto [fx, fy] : flow_destinations) {
                                moves.emplace_back("move", std::vector<int>{y, x}, std::vector<int>{fy, fx});
                            }
                        }
                    }
                    
                    // 3. River can push stones along its flow
                    for (auto [dx, dy] : dirs) {
                        int tx = x + dx, ty = y + dy;
                        if (!GameUtils::inBounds(tx, ty, rows, cols)) continue;
                        if (GameUtils::isOpponentScoreCell(tx, ty, player, rows, cols, score_cols)) continue;
                        
                        const auto& target = board[ty][tx];
                        if (!target.empty() && target.at("side") == "stone") {
                            // River can push stone - check where stone can go via river flow
                            auto flow_destinations = RiverFlowUtils::getRiverFlowDestinations(
                                board, x, y, tx, ty, player, rows, cols, score_cols, true);
                            for (auto [fx, fy] : flow_destinations) {
                                string pushed_owner = target.at("owner");
                                if (GameUtils::isOpponentScoreCell(fx, fy, pushed_owner, rows, cols, score_cols)) {
                                    // Can't push into opponent score area
                                    continue;
                                }
                                // Only add move if destination is valid
                                moves.emplace_back("push", std::vector<int>{y, x}, 
                                                 std::vector<int>{ty, tx}, std::vector<int>{fy, fx});
                            }
                        }
                    }
                    
                    // 4. River flip (river to stone)
                    moves.emplace_back("flip", std::vector<int>{y, x}, std::vector<int>{y, x});
                    
                    // 5. River rotation
                    moves.emplace_back("rotate", std::vector<int>{y, x}, std::vector<int>{y, x});
                }
            }
        }
        
        // Calculate river flow time consumed in this call
        long long river_flow_time_consumed = RiverFlowUtils::total_river_flow_time - river_flow_time_before;
        long long river_flow_calls_made = RiverFlowUtils::river_flow_call_count - river_flow_calls_before;
        
        // Report statistics periodically (every 100 move generations)
        static int move_gen_count = 0;
        static long long total_river_time_in_movegen = 0;
        static long long total_river_calls_in_movegen = 0;
        
        move_gen_count++;
        total_river_time_in_movegen += river_flow_time_consumed;
        total_river_calls_in_movegen += river_flow_calls_made;
        
        if (move_gen_count % 100 == 0) {
            double avg_river_time = static_cast<double>(total_river_time_in_movegen) / move_gen_count;
            double avg_river_calls = static_cast<double>(total_river_calls_in_movegen) / move_gen_count;
            if (verbose) {
                cout << "\n=== Move Generation: getRiverFlowDestinations Impact ===" << endl;
                cout << "Move generations: " << move_gen_count << endl;
                cout << "Avg river flow time per move gen: " << std::fixed << std::setprecision(2) << avg_river_time << " μs" << endl;
                cout << "Avg river flow calls per move gen: " << std::fixed << std::setprecision(1) << avg_river_calls << endl;
                cout << "Total river flow time: " << std::fixed << std::setprecision(2) << (total_river_time_in_movegen / 1000.0) << " ms" << endl;
                cout << "=========================================================\n" << endl;
            }
        }
        
        return moves;
    }


    static Move end_move_generator(const FastBoard& board, const std::string& player, int rows, int cols, const std::vector<int>& score_cols){
        if(player == "circle"){
            for(int row = 0;row<rows;row++){
                for(int col=0;col<cols;col++){
                    if(GameUtils::hasOwner(board[row][col],player)){
                        if(GameUtils::hasSide(board[row][col],"stone")){
                            return Move("flip",std::vector<int>{row,col},std::vector<int>{row,col},std::vector<int>{},"horizontal");
                        }else{
                            return Move("rotate",std::vector<int>{row,col},std::vector<int>{row,col});
                        }
                    }
                }
            }
        }else{
            for(int row = rows-1;row>=0;row--){
                for(int col=0;col<cols;col++){
                    if(GameUtils::hasOwner(board[row][col],player)){
                        if(GameUtils::hasSide(board[row][col],"stone")){
                            return Move("flip",std::vector<int>{row,col},std::vector<int>{row,col},std::vector<int>{},"horizontal");
                        }else{
                            return Move("rotate",std::vector<int>{row,col},std::vector<int>{row,col});
                        }
                    }
                }
            }

       }
       // Fallback return if no pieces found
       return Move("flip", std::vector<int>{0,0}, std::vector<int>{0,0}, std::vector<int>{}, "horizontal");
    }

};

std::vector<std::pair<int, int>> MoveGenerator::directions = {{1,0}, {-1,0}, {0,1}, {0,-1}};

// ---- Move Application ----
class MoveApplier {
public:
    static bool applyMove(FastBoard& board, const Move& move, const std::string& player,
                         int rows, int cols, const std::vector<int>& score_cols, UndoRecord* undo = nullptr) {
        if (undo) undo->reset();
        if (move.action == "move") {
            return applyMoveAction(board, move, player, rows, cols, score_cols, undo);
        } else if (move.action == "push") {
            return applyPushAction(board, move, player, rows, cols, score_cols, undo);
        } else if (move.action == "flip") {
            return applyFlipAction(board, move, player, rows, cols, score_cols, undo);
        } else if (move.action == "rotate") {
            return applyRotateAction(board, move, player, rows, cols, score_cols, undo);
        }
        return false;
    }

    static void unmake(FastBoard& board, const UndoRecord& undo) {
        if (undo.has_from) {
            board[undo.from_r][undo.from_c] = undo.prev_from;
        }
        if (undo.has_to) {
            board[undo.to_r][undo.to_c] = undo.prev_to;
        }
        if (undo.has_push) {
            board[undo.push_r][undo.push_c] = undo.prev_push;
        }
    }
    
private:
    static bool applyMoveAction(FastBoard& board, const Move& move, const std::string& player,
                               int rows, int cols, const std::vector<int>& score_cols, UndoRecord* undo) {
        if (move.from.size() != 2 || move.to.size() != 2) return false;
        
        int fx = move.from[1], fy = move.from[0];
        int tx = move.to[1], ty = move.to[0];
        
        if (!GameUtils::inBounds(fx, fy, rows, cols) || 
            !GameUtils::inBounds(tx, ty, rows, cols)) return false;
        if (GameUtils::isOpponentScoreCell(tx, ty, player, rows, cols, score_cols)) return false;
        
        auto& fromCell = board[fy][fx];
        auto& toCell = board[ty][tx];
        
        if (fromCell.empty() || fromCell.at("owner") != player) return false;
        
        if (toCell.empty()) {
            // Simple move
            if (undo) {
                undo->captureFrom(fy, fx, fromCell);
                undo->captureTo(ty, tx, toCell);
            }
            toCell = fromCell;
            fromCell.clear();
            return true;
        } else if (!move.pushed_to.empty()) {
            // Move with push - fix coordinate consistency 
            int px = move.pushed_to[1], py = move.pushed_to[0];
            if (!GameUtils::inBounds(px, py, rows, cols) || !board[py][px].empty()) return false;
            
            if (undo) {
                undo->captureFrom(fy, fx, fromCell);
                undo->captureTo(ty, tx, toCell);
                undo->capturePush(py, px, board[py][px]);
            }
            board[py][px] = toCell;
            toCell = fromCell;
            fromCell.clear();
            return true;
        }
        return false;
    }
    
    static bool applyPushAction(FastBoard& board, const Move& move, const std::string& player,
                               int rows, int cols, const std::vector<int>& score_cols, UndoRecord* undo) {
        if (move.from.size() != 2 || move.to.size() != 2 || move.pushed_to.size() != 2) return false;
        
        int fx = move.from[1], fy = move.from[0];
        int tx = move.to[1], ty = move.to[0];
        int px = move.pushed_to[1], py = move.pushed_to[0];
        
        if (!GameUtils::inBounds(fx, fy, rows, cols) || 
            !GameUtils::inBounds(tx, ty, rows, cols) ||
            !GameUtils::inBounds(px, py, rows, cols)) return false;
            
        auto &fromCell = board[fy][fx];
        auto &toCell = board[ty][tx];
        auto &pushCell = board[py][px];
        
        if (fromCell.empty() || fromCell.at("owner") != player) return false;
        if (toCell.empty() || !pushCell.empty()) return false;
        string pushed_owner = toCell.at("owner");

        if (GameUtils::isOpponentScoreCell(px, py, pushed_owner, rows, cols, score_cols)) {
            return false; // Can't push into opponent score area
        }
        if(GameUtils::isOpponentScoreCell(tx, ty, player, rows, cols, score_cols)){
            return false; // Can't push from opponent score area
        }

        if (undo) {
            undo->captureFrom(fy, fx, fromCell);
            undo->captureTo(ty, tx, toCell);
            undo->capturePush(py, px, pushCell);
        }
        
        pushCell = toCell;
        toCell = fromCell;
        fromCell.clear();

        auto& mover = board[ty][tx];
        if (mover.at("side") == "river") {
            mover.set("side", "stone");
            mover.set("orientation", "");
        }
        return true;
    }
    
    static bool applyFlipAction(FastBoard& board, const Move& move, const std::string& player,
                               int rows, int cols, const std::vector<int>& score_cols, UndoRecord* undo) {
        if (move.from.size() != 2) {
            return false;
        }
        
        int fx = move.from[1], fy = move.from[0];
        if (!GameUtils::inBounds(fx, fy, rows, cols)) {

            return false;
        }
        
        auto& cell = board[fy][fx];
        if (cell.empty() || cell.at("owner") != player) {
            return false;
        }
        if (undo) {
            undo->captureFrom(fy, fx, cell);
        }
        
        if (cell.at("side") == "stone") {
            // Stone to river
            if (move.orientation.empty()) {
                return false;
            }
            cell.set("side", "river");
            cell.set("orientation", move.orientation);
        } else {
            // River to stone
            cell.set("side", "stone");
            cell.set("orientation", "");
        }
        return true;
    }
    
    static bool applyRotateAction(FastBoard& board, const Move& move, const std::string& player,
                                 int rows, int cols, const std::vector<int>& score_cols, UndoRecord* undo) {
        if (move.from.size() != 2) return false;
        
        int fx = move.from[1], fy = move.from[0];
        if (!GameUtils::inBounds(fx, fy, rows, cols)) return false;
        
        auto& cell = board[fy][fx];
        if (cell.empty() || cell.at("owner") != player || cell.at("side") != "river") return false;
        
        if (undo) {
            undo->captureFrom(fy, fx, cell);
        }
        std::string current_ori = cell.at("orientation");
        cell.set("orientation", (current_ori == "horizontal") ? "vertical" : "horizontal");
        return true;
    }
};

// ---- Feature-Based Evaluation System ----
struct EvaluationWeights {
    double scoring_pieces = 150.144;        // Pieces in winning positions
    double scoring_pieces_negative =149.41;
    double avengers_end_game = 0;   // Bonus for having both rivers in scoring area
    double piece_advancement = 4;       // Proximity-weighted advancement toward opponent
    double piece_advancement_negative = 4;
    double piece_advancement_col = 0;
    double piece_advancement_col_negative = 0;
    double scoreinsingle = 0;   // Having 3 in scoring area with one empty (near win)
    double scoreinsingleneg =0;
    double mobility = 0;                // Number of available moves  
    double mobilityneg = 0;
    double river_connectivity = 3;      // River piece positioning - INCREASED for strategic importance
    double defensive_position = 0;      // Blocking opponent advancement
    double defensive_position_negative = 0;
    double defense_from_river_attack = 2;
    double defense_from_river_attack_negative = 2;
    double reaching_border = 30;       // block
    double reaching_border_negative = 30;
    double immediate_threats = 80;    // trapped
    double opponent_threats =  80;  
    // double river_diversity = 1.0;         // Balance between horizontal and vertical rivers
    double opponent_trapped_stones = 0;  // Opponent pieces with zero legal moves
    double imminent_win = 50.350;          // Forced wins detectable in ≤N plies (massive tactical bonus)
    double imminent_loss = 50.730;        // Forced losses detectable in ≤N plies (massive defensive priority)
    double river_win = 1.1;
    double attack_from_behind = 25;    // Attack from behind feature
    double attack_from_behind_negative = 25; // Opponent attack from behind (negative)
    // Weight persistence methods
    
    
    // Helper function to bound weight values
    double boundWeight(double weight) {
        return std::max(MIN_WEIGHT, std::min(MAX_WEIGHT, weight));
    }
        
    
};

// ---- Feature Calculator ----
class FeatureCalculator {
public:
    // Thread-local buffers for attack_from_behind functions to avoid allocations
    static inline thread_local std::vector<int> afb_distances;
    static inline thread_local std::queue<std::pair<int,int>> afb_queue;
    
    // Helper to index flattened distance array
    static inline int idx(int r, int c, int cols) { return r * cols + c; }

      vector<double> feature_calculation_help(const FastBoard& board, const std::string& player,
                                           const std::string& opponent, int rows, int cols,
                                           const std::vector<int>& score_cols){
            vector<double> result;
            double score = 0;
            double score_neg = 0;

            double my_score_stones = GameUtils::countWinningPieces(board, player, rows, cols, score_cols)/2;
            double opponent_score_stones = GameUtils::countWinningPieces(board,opponent,rows,cols,score_cols)/2;
            double ans_for_imminent_win = 0;
            
            bool is_imminent_win = false;
            bool is_imminent_loss = false;
            double ans_for_imminent_loss = 0;
             int target_score_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
             if(my_score_stones>=4){
                ans_for_imminent_win = 1000;
                is_imminent_win = true;
             }
             if(opponent_score_stones >=4){
                ans_for_imminent_loss = 1000;
                is_imminent_loss = true;
             }
                
 double advancement_score = 0.0;
 double advancement_score_neg = 0.0;
 double trapped_count = 0.0;
        // Determine opponent's score row (where we want to reach)
        // int target_score_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        int defend_row = (opponent == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < cols; col++) {
                const auto& cell = board[row][col];
                if (GameUtils::hasOwner(cell, player)) {
                    
                    // Calculate distance to opponent's score row
                    int distance_to_target = 13 - std::abs(row - target_score_row);
                    
                    // Convert distance to advancement score (closer = higher score)
                    // Use exponential decay to heavily favor pieces very close to scoring

                    advancement_score += distance_to_target/13.0 ;
                }


                 if (GameUtils::hasOwner(cell, opponent)) {
                    
                    // Calculate distance to opponent's score row
                    int distance_to_target = 13 - std::abs(row - defend_row);
                    
                    // Convert distance to advancement score (closer = higher score)
                    // Use exponential decay to heavily favor pieces very close to scoring

                    advancement_score_neg += distance_to_target/13.0 ;
                }

                 if (GameUtils::hasOwner(cell, opponent)) {
                    if(opponent == "circle" && row <= target_score_row){
                        int manhatten = 100;
                        for(int column:score_cols){
                            if(board[target_score_row][column].empty()){
                                manhatten = std::min(manhatten, abs(row - target_score_row) + abs(col - column));
                            }
                        }
                        score_neg+= (12 - manhatten);
                    }else if(opponent == "square" && row >= target_score_row){
                        int manhatten = 100;
                        for(int column:score_cols){
                            if(board[target_score_row][column].empty()){
                                manhatten = std::min(manhatten, abs(row - target_score_row) + abs(col - column));
                            }
                        }
                        score_neg+= (12 - manhatten);
                    }
                }

                  if (GameUtils::hasOwner(cell, player)) {
                    if(player == "circle" && row <= target_score_row){
                        int manhatten = 100;
                        for(int column:score_cols){
                            if(board[target_score_row][column].empty()){
                                manhatten = std::min(manhatten, abs(row - target_score_row) + abs(col - column));
                            }
                        }
                        score+= (12 - manhatten);
                    }else if(player == "square" && row >= target_score_row){
                        int manhatten = 100;
                        for(int column:score_cols){
                            if(board[target_score_row][column].empty()){
                                manhatten = std::min(manhatten, abs(row - target_score_row) + abs(col - column));
                            }
                        }
                        score+= (12 - manhatten);
                    }
                }


                // if (cell.empty() || cell.at("owner") != opponent) {goto label;}
                
                // Check if this opponent piece has any legal moves
               
                 auto valid_targets = RiverFlowUtils::computeValidTargets(board, col, row, 
                                                                       opponent, rows, cols, score_cols);
                if (valid_targets.empty()) {
                    trapped_count++;
                }
                label:
                if(my_score_stones >= 3){
                    for(auto score_col: score_cols){
                        auto target_cell = board[target_score_row][score_col];
                        if(target_cell.empty()){
                            if(!cell.empty() && cell.at("owner") == player){
                                auto valid_targets = RiverFlowUtils::computeValidTargets(board,col,row,player,rows,cols,score_cols);
                                for(auto [target_col,target_row]: valid_targets){
                                    if(target_row == target_score_row && target_col == score_col){
                                            if(!is_imminent_win){
                                                ans_for_imminent_win = 0.8;
                                                is_imminent_win = true;
                                            }
                                    }
                                }
                            }
                        }
                    }
                }


                if(my_score_stones >= 2){
                    int reachable_score_positions = 0;
                    for(auto score_col: score_cols){
                        auto target_cell = board[target_score_row][score_col];
                        if(target_cell.empty()){
                            if(!cell.empty() && cell.at("owner") == player){
                                int distance = std::abs(row - target_score_row) + std::abs(col - score_col);
                                if(distance <= 3){
                                    reachable_score_positions++;
                                }
                            }
                        }
                    }
                if(reachable_score_positions >=2){
                    if(!is_imminent_win){
                        ans_for_imminent_win = 0.3;
                    } else if (reachable_score_positions >= 1){
                        if(!is_imminent_win){
                            ans_for_imminent_win = 0.1;
                        }
                    }
                }
                }






                  if(opponent_score_stones >= 3){
                    for(auto score_col: score_cols){
                        auto target_cell = board[defend_row][score_col];
                        if(target_cell.empty()){
                            if(!cell.empty() && cell.at("owner") == opponent){
                                auto valid_targets = RiverFlowUtils::computeValidTargets(board,col,row,opponent,rows,cols,score_cols);
                                for(auto [target_col,target_row]: valid_targets){
                                    if(target_row == defend_row && target_col == score_col){
                                            if(!is_imminent_loss){
                                                ans_for_imminent_loss = 0.8;
                                                is_imminent_loss = true;
                                            }
                                    }
                                }
                            }
                        }
                    }
                }


                if(opponent_score_stones >= 2){
                    int reachable_score_positions = 0;
                    for(auto score_col: score_cols){
                        auto target_cell = board[defend_row][score_col];
                        if(target_cell.empty()){
                            if(!cell.empty() && cell.at("owner") == opponent){
                                int distance = std::abs(row - defend_row) + std::abs(col - score_col);
                                if(distance <= 3){
                                    reachable_score_positions++;
                                }
                            }
                        }
                    }
                if(reachable_score_positions >=2){
                    if(!is_imminent_loss){
                        ans_for_imminent_loss = 0.3;
                    } else if (reachable_score_positions >= 1){
                        if(!is_imminent_loss){
                            ans_for_imminent_loss = 0.1;
                        }
                    }
                }
                }
                
            }
        }
        result.push_back(advancement_score/12);
        result.push_back(advancement_score_neg/12);
        result.push_back(trapped_count/12);
        result.push_back(ans_for_imminent_win);
        result.push_back(ans_for_imminent_loss);
        result.push_back(score/132);
        result.push_back(score_neg/132);
        // return advancement_score/12 ;

        return result;

                                           }
    // Feature 0: Scoring pieces (pieces in winning positions)
    static double calculateScoringPieces(const FastBoard& board, const std::string& player,
                                        const std::string& opponent, int rows, int cols,
                                        const std::vector<int>& score_cols) {
        
        double playerScoring = GameUtils::countWinningPieces(board, player, rows, cols, score_cols);
        // double opponentScoring = GameUtils::countWinningPieces(board, opponent, rows, cols, score_cols);
        return (playerScoring*playerScoring)/(2*score_cols.size());
    }

    static double calculateOpponentScoringPiecesNegative(const FastBoard& board, const std::string& player,
                                        const std::string& opponent, int rows, int cols,
                                        const std::vector<int>& score_cols) {
        
        // double playerScoring = GameUtils::countWinningPieces(board, player, rows, cols, score_cols);
        double opponentScoring = GameUtils::countWinningPieces(board, opponent, rows, cols, score_cols);
        return -(opponentScoring*opponentScoring)/(2*score_cols.size());
    }
    

    static double calculateAvengersEndGame(const FastBoard& board, const std::string& player, 
        const std::string& opponent, int rows, int cols,const std::vector<int>& score_cols){
            double rivers = 0;
            int target_score_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
            int other_row = (player == "circle") ? GameUtils::topScoreRow()+2 : GameUtils::bottomScoreRow(rows)-2;
            int another_row = (player == "circle") ? GameUtils::topScoreRow()-1 : GameUtils::bottomScoreRow(rows)+1;
            for(int col =0; col<cols;col++){
                const auto& cell = board[other_row][col];
                const auto& cell2 = board[another_row][col];
                if(GameUtils::hasOwner(cell,player) && GameUtils::hasSide(cell,"river") && cell.at("orientation") == "horizontal"){
                    rivers += 1;
                }
                if(GameUtils::hasOwner(cell2,player) && GameUtils::hasSide(cell2,"river") && cell2.at("orientation") == "horizontal"){
                    rivers += 1;
                }
            }


            int defense_row = (opponent == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
            
            return rivers;

        }

    


static double calculateattackfrombehind(const FastBoard& board, const std::string& player, 
        const std::string& opponent, int rows, int cols,const std::vector<int>& score_cols){
        int my_score_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        
        // Find all empty score columns
        std::vector<int> empty_score_cols;
        for (int col : score_cols) {
            if (board[my_score_row][col].empty()) {
                empty_score_cols.push_back(col);
            }
        }
        
        if (empty_score_cols.empty()) {
            return 50000; // No empty scoring positions
        }
        
        // Define the region of interest: [my_score_row - 2, my_score_row + 2] x [0, cols-1]
        int min_row = std::max(0, my_score_row - 2);
        int max_row = std::min(rows - 1, my_score_row + 2);
        
        // Initialize distance grid (using -1 for unvisited)
        std::vector<std::vector<int>> distances(rows, std::vector<int>(cols, -1));
        
        // Multi-source BFS from all empty score columns
        std::queue<std::pair<int, int>> q;
        for (int col : empty_score_cols) {
            q.push({my_score_row, col});
            distances[my_score_row][col] = 0;
        }
        
        // BFS directions (up, down, left, right)
        const int dr[] = {-1, 1, 0, 0};
        const int dc[] = {0, 0, -1, 1};
        
        while (!q.empty()) {
            auto [r, c] = q.front();
            q.pop();
            
            int current_dist = distances[r][c];
            
            for (int i = 0; i < 4; i++) {
                int nr = r + dr[i];
                int nc = c + dc[i];
                
                // Check bounds and if in region of interest
                if (nr < min_row || nr > max_row || nc < 0 || nc >= cols) continue;
                if (distances[nr][nc] != -1) continue; // Already visited
                
                const auto& cell = board[nr][nc];
                
                // Treat opponent pieces as walls (don't traverse through them)
                if (GameUtils::hasOwner(cell, opponent)) {
                    continue;
                }
                
                // Mark distance and add to queue
                distances[nr][nc] = current_dist + 1;
                q.push({nr, nc});
            }
        }
        
        // Calculate score based on distances to my pieces
        int score = 1000;
        int max_distance = (max_row - min_row + 1) + (cols - 1); // Max possible distance in region
        
        for (int r = min_row; r <= max_row; r++) {
            for (int c = 0; c < cols; c++) {
                const auto& cell = board[r][c];
                if(r== my_score_row && GameUtils::isScoreCol(c,score_cols)){
                    continue;
                }
                if (GameUtils::hasOwner(cell, player)) {
                    if (distances[r][c] != -1) {
                        // Piece is reachable - shorter distance is better
                        score = min(score,distances[r][c]);
                    }
                    // If distance is -1 (blocked by opponent), contribute 0
                }
            }
        }
        min_bfs_depth = score;
        if(score==1000){
            return 0;
        }
       
        if(rows > 13){
            if(empty_score_cols.size() <= 2 && min_bfs_depth <= 6){
                return 5*(5-min_bfs_depth);
            }
        }else{
            if(empty_score_cols.size() == 1 && min_bfs_depth <= 4){
                return 5*(5-min_bfs_depth);
            }
        }
        
        if(rows > 13){
            if(empty_score_cols.size() <= 3 || min_bfs_depth <= 4){
                return 2*(5-min_bfs_depth);
            }
        }else{
            if(empty_score_cols.size() <= 2 || min_bfs_depth <= 3){
            return 2*(5-min_bfs_depth);
            }
        }

        if(rows>13){
            if(min_bfs_depth <=9){
                return (5-min_bfs_depth);
            }
        }else{
            if(min_bfs_depth <=5){
                return (5-min_bfs_depth);
            }
        }
        return 0;
    }  


static double calculateattackfrombehindnegative(const FastBoard& board, const std::string& player, 
        const std::string& opponent, int rows, int cols,const std::vector<int>& score_cols){
        int my_score_row = (player != "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        
        // Find all empty score columns
        std::vector<int> empty_score_cols;
        for (int col : score_cols) {
            if (board[my_score_row][col].empty()) {
                empty_score_cols.push_back(col);
            }
        }
        
        if (empty_score_cols.empty()) {
            return 10; // No empty scoring positions
        }
        
        // Define the region of interest: [my_score_row - 2, my_score_row + 2] x [0, cols-1]
        int min_row = std::max(0, my_score_row - 2);
        int max_row = std::min(rows - 1, my_score_row + 2);
        
        // Initialize distance grid (using -1 for unvisited)
        std::vector<std::vector<int>> distances(rows, std::vector<int>(cols, -1));
        
        // Multi-source BFS from all empty score columns
        std::queue<std::pair<int, int>> q;
        for (int col : empty_score_cols) {
            q.push({my_score_row, col});
            distances[my_score_row][col] = 0;
        }
        
        // BFS directions (up, down, left, right)
        const int dr[] = {-1, 1, 0, 0};
        const int dc[] = {0, 0, -1, 1};
        
        while (!q.empty()) {
            auto [r, c] = q.front();
            q.pop();
            
            int current_dist = distances[r][c];
            
            for (int i = 0; i < 4; i++) {
                int nr = r + dr[i];
                int nc = c + dc[i];
                
                // Check bounds and if in region of interest
                if (nr < min_row || nr > max_row || nc < 0 || nc >= cols) continue;
                if (distances[nr][nc] != -1) continue; // Already visited
                
                const auto& cell = board[nr][nc];
                
                // Treat opponent pieces as walls (don't traverse through them)
                if (GameUtils::hasOwner(cell, player)) {
                    continue;
                }
                
                // Mark distance and add to queue
                distances[nr][nc] = current_dist + 1;
                q.push({nr, nc});
            }
        }
        
        // Calculate score based on distances to my pieces
        double score = 0.0;
        int max_distance = (max_row - min_row + 1) + (cols - 1); // Max possible distance in region
        
        for (int r = min_row; r <= max_row; r++) {
            for (int c = 0; c < cols; c++) {
                const auto& cell = board[r][c];
                if(r== my_score_row && GameUtils::isScoreCol(c,score_cols)){
                    continue;
                }
                if (GameUtils::hasOwner(cell, opponent)) {
                    if (distances[r][c] != -1) {
                        // Piece is reachable - shorter distance is better
                        score = std::min(score, 1.0*distances[r][c]);
                    }
                    // If distance is -1 (blocked by opponent), contribute 0
                }
            }
        }
        if(rows >13){
            if(score <= 9){
                return -(5 - score);
            }
        }else{
            if(score <= 5){
                return -(5 - score);
            }
        }
        return 0;
    }  
    

    // Feature 1: Piece advancement toward opponent
    static double calculatePieceAdvancement(const FastBoard& board, const std::string& player,
                                           const std::string& opponent, int rows, int cols, const std::vector<int>& score_cols) {
        double advancement_score = 0.0;
        int pieces_upperclass = 0;
        static vector<vector<double>> gradients;
        if(rows==13){
            gradients = gradients13;
        }
        else if(rows==15){
             gradients = gradients15;
        }
        else{
            gradients = gradients17;
        }
        for(int r = 0;r<rows;r++){
                for(int c=0;c<cols;c++){
                    if(GameUtils::hasOwner(board[r][c], player)) {
                        if(player == "circle"){
                            advancement_score += gradients[r][c];
                            if(r >= 0 && r <= GameUtils::topScoreRow()+1){
                                pieces_upperclass++;
                            }
                        }else{
                            advancement_score += gradients[rows - 1 - r][c];
                            if(r < rows && r >= GameUtils::bottomScoreRow(rows)-1){
                                pieces_upperclass++;
                            }
                            
                        }
                    }
                }
            }

        if(pieces_upperclass == score_cols.size()+1){
            advancement_score /=2;
        }else if(pieces_upperclass == score_cols.size()+2){
            advancement_score /=3;
        }else if(pieces_upperclass >= score_cols.size()+3){
            advancement_score /=6;
        }
        // if(pieces_upperclass >= 1.3 * score_cols.size() && min_bfs_depth <= 4){
        //     advancement_score -= (11 - min_bfs_depth)*pieces_upperclass;
        // }
        return advancement_score;
    }


    // Feature 1: Piece advancement toward opponent
    static double calculatePieceAdvancementNegative(const FastBoard& board, const std::string& player,
                                           const std::string& opponent, int rows, int cols) {
        double advancement_score = 0.0;
        if(rows==13){
            for(int r = 0;r<rows;r++){
                for(int c=0;c<cols;c++){
                    if(GameUtils::hasOwner(board[r][c], opponent)) {
                        if(player != "circle"){
                            advancement_score += gradients13[r][c];
                        }else{
                            advancement_score += gradients13[rows - 1 - r][c];
                        }
                    }
                }
            }
        }
        else if(rows==15){
             for(int r = 0;r<rows;r++){
                for(int c=0;c<cols;c++){
                    if(GameUtils::hasOwner(board[r][c], opponent)) {
                        if(player != "circle"){
                            advancement_score += gradients15[r][c];
                        }else{
                            advancement_score += gradients15[rows - 1 - r][c];
                        }
                    }
                }
            }
        }
        else{
             for(int r = 0;r<rows;r++){
                for(int c=0;c<cols;c++){
                    if(GameUtils::hasOwner(board[r][c], opponent)) {
                        if(player != "circle"){
                            advancement_score += gradients17[r][c];
                        }else{
                            advancement_score += gradients17[rows - 1 - r][c];
                        }
                    }
                }
            }
        }

        return -advancement_score;
    }

       static double calculatePieceColumn(const FastBoard& board, const std::string& player,
                                           const std::string& opponent, int rows, int cols, const std::vector<int>& score_cols) {
        double advancement_score = 0.0;
        vector<double> gradients;
        
        // Determine opponent's score row (where we want to reach)
        int target_score_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        // vector<double> gradients;
        double distance_to_target;
        if(rows==13){
            gradients = gradients13_col;
        }
        else if(rows==15){
            gradients = gradients15_col;
        }
        else{
            gradients = gradients17_col;
        }
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < cols; col++) {
                const auto& cell = board[row][col];
                if (GameUtils::hasOwner(cell, player)) {
                    // Calculate distance to opponent's score row
                    if(col< score_cols[0]){
                        distance_to_target =  gradients[col];
                    
                    // Convert distance to advancement score (closer = higher score)
                    // Use exponential decay to heavily favor pieces very close to scoring

                        advancement_score += distance_to_target/cols ;
                    }
                    else if(col>score_cols[score_cols.size()-1]){
                    
                    // Calculate distance to opponent's score row
                        distance_to_target =  gradients[col];
                        
                        // Convert distance to advancement score (closer = higher score)
                        // Use exponential decay to heavily favor pieces very close to scoring

                        advancement_score += distance_to_target/cols ;
                    }
                }
            }
        }

        return advancement_score/rows ;
    }
    
     static double calculatePieceColumnOpponent(const FastBoard& board, const std::string& player,
                                           const std::string& opponent, int rows, int cols, const std::vector<int>& score_cols) {
        double advancement_score = 0.0;
        vector<double> gradients;
        double distance_to_target;
        // Determine opponent's score row (where we want to reach)
        // int defend_row = (opponent == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        if(rows==13){
            gradients = gradients13_col;
        }
        else if(rows==15){
            gradients = gradients15_col;
        }
        else{
            gradients = gradients17_col;
        }
        // vector<double> gradients;
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < cols; col++) {
                const auto& cell = board[row][col];
                if (GameUtils::hasOwner(cell, opponent)) {
                    // Calculate distance to opponent's score row
                    if(col< score_cols[0]){
                        distance_to_target =  gradients[std::abs(col)];
                        
                        // Convert distance to advancement score (closer = higher score)
                        // Use exponential decay to heavily favor pieces very close to scoring

                        advancement_score += distance_to_target/cols ;
                    }else if(col>score_cols[score_cols.size()-1]){
                        
                        // Calculate distance to opponent's score row
                        distance_to_target =  gradients[col];
                        
                        // Convert distance to advancement score (closer = higher score)
                        // Use exponential decay to heavily favor pieces very close to scoring

                        advancement_score += distance_to_target/cols ;
                    }
                }
            }
        }

        return -advancement_score/rows ;
    }
    
    static double calculateScoreinsinglemove(const FastBoard& board, const std::string& player,
    const std::string& opponent, int rows, int cols,const std::vector<int>& score_cols,vector<Move>& playerMoves){
       
        int my_target_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        std::set<pair<int,int>> can_score;
        int pieces_already_in_scoring = 0;  
        for(int column: score_cols){
            if(!board[my_target_row][column].empty() && GameUtils::hasOwner(board[my_target_row][column], player)){
                pieces_already_in_scoring++;
            }
        }
        for (const auto& move : playerMoves) {
            int dest_row = move.to[0];
            if(move.action == "push"){
                dest_row = move.pushed_to[0];
            }
            if (move.action == "move" && dest_row == my_target_row && GameUtils::isScoreCol(move.to[1], score_cols)) {
                if(move.from[0] == my_target_row && GameUtils::isScoreCol(move.from[1], score_cols))continue;
                if(board[move.to[0]][move.to[1]].empty()){
                    
                    can_score.insert({move.from[0],move.from[1]});
                }
               
                
            }
            if(move.action == "push" && dest_row == my_target_row && GameUtils::isScoreCol(move.pushed_to[1], score_cols)) {
                if(move.from[0] == my_target_row && GameUtils::isScoreCol(move.from[1], score_cols))continue;
                if(board[move.pushed_to[0]][move.pushed_to[1]].empty()){
                   
                    can_score.insert({move.to[0],move.to[1]});
                }
               
            }
        }
        
        int immediate_scores_set = can_score.size();
        if(pieces_already_in_scoring >= score_cols.size()-1 && immediate_scores_set>0){
            return 10.0;
        }
        if(pieces_already_in_scoring + immediate_scores_set >= score_cols.size()){
            return immediate_scores_set * 2.0 / (score_cols.size());
        }
        return immediate_scores_set * 1.0 / (score_cols.size());
    }

      static double calculateScoreinsinglemoveNegative(const FastBoard& board, const std::string& player,
    const std::string& opponent, int rows, int cols,const std::vector<int>& score_cols,vector<Move>& opponentmoves){
        
        int my_defend_row = (opponent == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        set<pair<int,int>> can_score;


        int pieces_already_in_scoring = 0;  
        for(int column: score_cols){
            if(!board[my_defend_row][column].empty() && GameUtils::hasOwner(board[my_defend_row][column], opponent)){
                pieces_already_in_scoring++;
            }
        }

        for (const auto& move : opponentmoves) {
            int dest_row = move.to[0];
            if(move.action == "push"){
                dest_row = move.pushed_to[0];
            }
            if (move.action == "move" && dest_row == my_defend_row && GameUtils::isScoreCol(move.to[1], score_cols)) {
                if(move.from[0] == my_defend_row)continue;
                
                if(board[move.to[0]][move.to[1]].empty()){
                   can_score.insert({move.from[0],move.from[1]});
                }
                
            }
            if(move.action == "push" && dest_row == my_defend_row && GameUtils::isScoreCol(move.pushed_to[1], score_cols)) {
                if(move.from[0] == my_defend_row)continue;
                
                if(board[move.pushed_to[0]][move.pushed_to[1]].empty()){
                   can_score.insert({move.from[0],move.from[1]});
                }
               
            }

        }
        int immediate_scores_set = can_score.size();
        if(pieces_already_in_scoring >= score_cols.size()-1 && immediate_scores_set>0){
            return -10.0;
        }
        if(pieces_already_in_scoring + immediate_scores_set >= score_cols.size()){
            return immediate_scores_set * (-2.0) / (score_cols.size());
        }
        return immediate_scores_set * (-1.0) / (score_cols.size());
    }
    
    // Feature 2: Mobility (forward moves only - excludes backward retreat moves)
    static double calculateMobility(const FastBoard& board, const std::string& player,
                                  const std::string& opponent, int rows, int cols,
                                  const std::vector<int>& score_cols,vector<Move>& playerMoves,vector<Move>& opponentMoves) {
        int opponent_score_row = (opponent == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        
        // Count forward moves for player (moves that advance toward opponent's score area)
        int player_forward_moves = 0;
        for (const auto& move : playerMoves) {
            int dest_row = move.to[0];
            if(move.action == "push"){
                dest_row = move.pushed_to[0];
            }
            // Check if move advances toward opponent's score area
            if (player == "circle") {
                // Circle advances toward bottom (higher row numbers)
                if (dest_row <= opponent_score_row) {
                    player_forward_moves++;
                }
            } else {
                // Square advances toward top (lower row numbers)
                if (dest_row >= opponent_score_row) {
                    player_forward_moves++;
                }
            }
        }
        
       
            
        
        return (player_forward_moves) * 1.0 / (rows * cols);
    }

    static double CalculateRiverPossibilityInWinning(const FastBoard& board,const std::string& player,const std::string& opponent,int rows,int cols,const std::vector<int> score_cols){
        int myscorerow = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        return 0;
    }

     // Feature 2: Mobility (forward moves only - excludes backward retreat moves)
    static double calculateOpponentMobilityNegative(const FastBoard& board, const std::string& player,
                                  const std::string& opponent, int rows, int cols,
                                  const std::vector<int>& score_cols,vector<Move>& playerMoves,vector<Move>& opponentMoves) {
        // return 0;
        
        int player_score_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        
       
        int opponent_forward_moves = 0;
        for (const auto& move : opponentMoves) {
            int dest_row = move.to[0];
            if(move.action == "push"){
                dest_row = move.pushed_to[0];
            }
            // Check if opponent move advances toward our score area
            if (opponent == "circle") {
                // Circle advances toward bottom (higher row numbers)
                if (dest_row <= player_score_row) {
                    opponent_forward_moves++;
                }
            } else {
                // Square advances toward top (lower row numbers)
                if (dest_row >= player_score_row) {
                    opponent_forward_moves++;
                }
            }
        }
        
        return ( opponent_forward_moves) * (-1.0) / (rows * cols);
    }
    
 
    static double evalHorizontalRiversForSide(const FastBoard& board,
                                              const std::string& side,
                                              int rows, int cols,
                                              const std::vector<int>& score_cols)
    {
        const std::string opponent = GameUtils::getOpponent(side);

        int my_score_row  = (side == "circle")
                            ? GameUtils::topScoreRow()
                            : GameUtils::bottomScoreRow(rows);
        int opp_score_row = (opponent == "circle")
                            ? GameUtils::topScoreRow()
                            : GameUtils::bottomScoreRow(rows);

        // From my scoring row into MY territory
        int dir_from_my  = (side == "circle") ? +1 : -1;
        // From opponent scoring row towards the middle (our attacking direction)
        int dir_to_opp   = -dir_from_my;

        // rows just behind my scoring row (defensive / base band)
        int base_row1   = opp_score_row  + dir_to_opp;
        int base_row2   = opp_score_row  + 2 * dir_to_opp;

        // rows near opponent scoring row (attacking band)
        int atk_row1    = my_score_row;
        int atk_row2    = my_score_row + dir_from_my;
        int atk_row3    = my_score_row + dir_to_opp;
        int atk_row4    = my_score_row + 2*dir_from_my;

        auto in_score_band = [&](int c) {
            return std::find(score_cols.begin(), score_cols.end(), c) != score_cols.end();
        };

        auto row_is = [](int r, int a, int b) {
            return r == a || r == b;
        };

        // Scan horizontally from (r,c) until blocked
        auto scan_lane = [&](int r, int c, int dc) -> int {
            int x = c + dc;
            int len = 0;
            while (GameUtils::inBounds(x, r, rows, cols)) {
                // Don’t let lanes extend into opponent score cells for this side
                if (GameUtils::isOpponentScoreCell(x, r, side, rows, cols, score_cols)) {
                    break;
                }

                const auto& cell = board[r][x];
                // “Safe” squares: empty or our river
                if (cell.empty() ||
                    (GameUtils::hasSide(cell, "river") && cell.at("orientation") == "horizontal"))
                {
                    ++len;
                    x += dc;
                } else {
                    break;
                }
            }
            return len;
        };

        double base_score    = 0.0;
        double attack_score  = 0.0;
        double waste_penalty = 0.0;
        int horizontal_count = 0;

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const auto& cell = board[r][c];
                if (!GameUtils::hasOwner(cell, side)) continue;
                if (!GameUtils::hasSide(cell, "river")) continue;
                if (cell.at("orientation") != "horizontal") continue;

                ++horizontal_count;

                int dist_my  = std::abs(r - my_score_row);
                int dist_opp = std::abs(r - opp_score_row);

                // 1) Defensive/base rivers: just behind my scoring row
                if (row_is(r, base_row1, base_row2)) {
                    double coef = 1.0;
                    if (in_score_band(c)) coef += 0.5;         // little bonus in scoring columns
                    // prefer the row immediately adjacent to the score row
                    coef /= (1.0 + std::abs(r - base_row1));
                    base_score += coef;
                }

                // 2) Attacking rivers: around opponent scoring row
                if (row_is(r, atk_row1, atk_row2)) {
                    int lane_left  = scan_lane(r, c, -1);
                    int lane_right = scan_lane(r, c, +1);
                    double lane = lane_left + lane_right;

                    if (lane > 0) {
                        double central_bonus = in_score_band(c) ? 2 : 1.0;
                        attack_score += lane * central_bonus;
                    }
                }

                if(r==atk_row3 || r==atk_row4){
                    int lane_left  = scan_lane(r, c, -1);
                    int lane_right = scan_lane(r, c, +1);
                    double lane = lane_left + lane_right;

                    if (lane > 0) {
                        double central_bonus = in_score_band(c) ? 2 : 1.0;
                        attack_score += lane * central_bonus;
                    }
                }

                
                if(side == "circle"){
                    if (r > opp_score_row) {
                       waste_penalty++;
                    }
                } else {
                    if (r < opp_score_row) {
                        waste_penalty ++;
                    }
                }
            }
        }

        if (horizontal_count == 0) return 0.0;

        // Combine and roughly normalise by board width so values are in a reasonable range
        double value = 0.0;
        value += base_score;           // base structure
        value += attack_score;   // attacking structure (slightly discounted)
        value -= 2 * waste_penalty;  // penalise rivers far away from either band

        // cout<<"base_score: "<<base_score<<" attack_score: "<<attack_score<<" waste_penalty: "<<waste_penalty<<endl;

        return value / std::max(1, cols);
    }


     static double calculateRiverConnectivity(const FastBoard& board,
                                             const std::string& player,
                                             int rows, int cols,
                                             const std::vector<int>& score_cols)
    {
        std::string opponent = GameUtils::getOpponent(player);
        double my_value   = evalHorizontalRiversForSide(board, player,   rows, cols, score_cols);
        double opp_value  = evalHorizontalRiversForSide(board, opponent, rows, cols, score_cols);
        return my_value - opp_value;
    }

static const std::vector<double>& getColumnWeights(int cols) {
        if (cols == 12) return gradients13_col;
        if (cols == 14) return gradients15_col;
        return gradients17_col;
    }

    static void calculateRiverReach(const FastBoard& board,
                                   const std::string& river_owner,
                                   const std::string& blocking_player,
                                   int rows, int cols,
                                   const std::vector<double>& col_weight,
                                   std::vector<std::vector<double>>& reach) {
        int direction_multiplier = (river_owner == "circle") ? -1 : 1;

        int row_idx = 0;
        while (row_idx < rows) {
            int col_idx = 0;
            while (col_idx < cols) {
                const auto& current_cell = board[row_idx][col_idx];

                bool is_valid_river = GameUtils::hasOwner(current_cell, river_owner) &&
                                     GameUtils::hasSide(current_cell, "river") &&
                                     current_cell.at("orientation") == "vertical";

                if (is_valid_river) {
                    int step = 1;
                    while (step < rows) {
                        int target_row = row_idx + direction_multiplier * step;

                        if (!GameUtils::inBounds(col_idx, target_row, rows, cols)) {
                            break;
                        }

                        const auto& target_cell = board[target_row][col_idx];
                        bool is_blocked = !target_cell.empty() &&
                                         GameUtils::hasOwner(target_cell, blocking_player);

                        if (is_blocked) {
                            break;
                        }
                        if(river_owner == "circle" && target_row >= GameUtils::bottomScoreRow(rows)){
                            break;
                        }else if(river_owner == "square" && target_row <= GameUtils::topScoreRow()){
                            break;
                        }
                        reach[target_row][col_idx] = col_weight[col_idx];
                        step++;
                    }
                }

                col_idx++;
            }
            row_idx++;
        }
    }

    static double sumAndNormalizeReach(const std::vector<std::vector<double>>& reach, int rows, int cols) {
        double total = 0.0;
        for (const auto& row_vec : reach) {
            total += std::accumulate(row_vec.begin(), row_vec.end(), 0.0);
        }
        return total ;
    }


    static double calculateDefenseFromRiverAttack(const FastBoard& board, const std::string& player,
                                           int rows, int cols, const std::vector<int>& score_cols) {
        const auto& col_weight = getColumnWeights(cols);
        std::vector<std::vector<double>> reach(rows, std::vector<double>(cols, 0.0));

        std::string opponent = GameUtils::getOpponent(player);
        calculateRiverReach(board, player, opponent, rows, cols, col_weight, reach);

        return sumAndNormalizeReach(reach, rows, cols);
    }


    static double calculateDefenseFromRiverAttackNegative(const FastBoard& board, const std::string& player,
                                        int rows, int cols, const std::vector<int>& score_cols) {
        const auto& col_weight = getColumnWeights(cols);
        std::vector<std::vector<double>> reach(rows, std::vector<double>(cols, 0.0));

        std::string opponent = GameUtils::getOpponent(player);
        calculateRiverReach(board, opponent, player, rows, cols, col_weight, reach);

        return -sumAndNormalizeReach(reach, rows, cols);
    }


    static double calculateReachingBorder(const FastBoard& board, const std::string& player,
                                           int rows, int cols, const std::vector<int>& score_cols){
        string opponent = GameUtils::getOpponent(player);
        int flowdir = (opponent == "circle") ? -1 : 1;
        int BlockedRivers = 0;
        for(int r = 0;r<rows;r++){
            for(int c=0;c<cols;c++){
                if(GameUtils::hasOwner(board[r][c],opponent) && board[r][c].at("side") == "river" && board[r][c].at("orientation") == "vertical"){
                    int next = r + flowdir;
                    while(GameUtils::inBounds(c,next,rows,cols)){
                        const auto& cell = board[next][c];
                        next += flowdir;

                        if(cell.empty()){
                            continue;
                        }
                        else if(GameUtils::hasOwner(cell,player)){
                            if(cell.at("side") == "river" && cell.at("orientation") == "vertical"){
                                BlockedRivers++;
                                break;
                            }
                            else if(cell.at("side") == "stone" && abs(next - r) >1){
                                BlockedRivers++;
                                break;
                                
                            }
                        }
                        else{
                            break;
                        }
                    }
                }
            }
        }
        return BlockedRivers;

    }

    static double calculateReachingBorderNegative(const FastBoard& board, const std::string& player,
                                        int rows, int cols, const std::vector<int>& score_cols){

        int flowdir = (player == "circle") ? -1 : 1;
        int BlockedRivers = 0;
        string opponent = GameUtils::getOpponent(player);
        for(int r = 0;r<rows;r++){
            for(int c=0;c<cols;c++){
                if(GameUtils::hasOwner(board[r][c],player) && board[r][c].at("side") == "river" && board[r][c].at("orientation") == "vertical"){
                    int next = r + flowdir;
                    while(GameUtils::inBounds(c,next,rows,cols)){
                        const auto& cell = board[next][c];
                        next += flowdir;

                        if(cell.empty()){
                            continue;
                        }
                        else if(GameUtils::hasOwner(cell,opponent)){
                            if(cell.at("side") == "river" && cell.at("orientation") == "vertical"){
                                BlockedRivers++;
                                break;
                            }
                            else if(cell.at("side") == "stone" && abs(next - r) >1){
                                BlockedRivers++;
                                break;
                                
                            }
                        }
                        else{
                            break;
                        }
                    }
                }
            }
        }
        return -BlockedRivers;

}



    
    // Feature 8: Immediate threats (our stones one move from opponent score)
    static double calculateImmediateAttack(const FastBoard& board, const std::string& player,
                                           int rows, int cols, const std::vector<int>& score_cols) {
        int trapped_pieces = 0;
        string opponent = GameUtils::getOpponent(player);
        for(int r = 0;r<rows;r++){ 
            if(GameUtils::hasOwner(board[r][0], opponent)){
                trapped_pieces++;
            }
            if(GameUtils::hasOwner(board[r][cols-1], opponent)){
                trapped_pieces++;
            }
        }
        if(opponent == "square"){
            for(int c = 0; c<cols;c++){
                if(GameUtils::hasOwner(board[0][c], opponent)){
                    trapped_pieces++;
                }
            }
        }else{

            for(int c = 0; c<cols;c++){
                if(GameUtils::hasOwner(board[rows-1][c], opponent)){
                    trapped_pieces++;
                }
            }
        }

        return trapped_pieces;
        
    }
    
    // Feature 9: Opponent immediate threats
    static double calculateOpponentThreats(const FastBoard& board, const std::string& player,
                                         const std::string& opponent, int rows, int cols,
                                         const std::vector<int>& score_cols) {
        int trapped_pieces = 0;
        for(int r = 0;r<rows;r++){ 
            if(GameUtils::hasOwner(board[r][0], player)){
                trapped_pieces++;
            }
            if(GameUtils::hasOwner(board[r][cols-1], player)){
                trapped_pieces++;
            }
        }

        for(int c = 0; c<cols;c++){
            if(player == "circle"){
                if(GameUtils::hasOwner(board[rows-1][c], player)){
                    trapped_pieces++;
                }
            }else{
                if(GameUtils::hasOwner(board[0][c], player)){
                    trapped_pieces++;
                }
            }
        }

        return -trapped_pieces;
    }
    
  
    
    
    
    
    // Feature 25: Opponent Trapped Stones - Opponent pieces with zero legal moves
    static double calculateOpponentTrappedStones(const FastBoard& board, const std::string& player,
                                                const std::string& opponent, int rows, int cols,
                                                const std::vector<int>& score_cols) {
        // return 0;
        double trapped_count = 0;
        
        // Check each opponent piece
        for (int row = 0; row < rows; row++) {
            for (int col = 0; col < cols; col++) {
                const auto& cell = board[row][col];
                if (cell.empty() || cell.at("owner") != opponent) continue;
                const std::pair<int, int> dirs[4] = {{-1,0},{1,0},{0,-1},{0,1}};
                bool is_trapped = true;
                for(int i = 0;i<4;i++){
                    int new_row = row + dirs[i].first;
                    int new_col = col + dirs[i].second;
                    if(GameUtils::inBounds(new_col, new_row, rows, cols)){
                        const auto& adjacent_cell = board[new_row][new_col];
                        if(!adjacent_cell.empty() && adjacent_cell.at("side") == "river"){
                            is_trapped = false;
                            break;
                        }
                    }
                }
                if(is_trapped){
                    trapped_count++;
                }
            }
        }
        
        return static_cast<double>(trapped_count/cols);
    }
    
   
    
    // Feature 31: Imminent Win - Forced wins detectable in ≤N plies 
    static double calculateImminentWin(const FastBoard& board, const std::string& player,
                                      const std::string& opponent, int rows, int cols,
                                      const std::vector<int>& score_cols) {
                                       
        // Count current scoring pieces
        double original_score = GameUtils::countWinningPieces(board, player, rows, cols, score_cols);
        int need = score_cols.size();
        double my_score_stones = original_score/2;
        
        // If we already have 4+ stones, we've won
        if (my_score_stones >= need) {
            return 10000000.0; // Maximum imminent win signal
        }
        if(original_score >= 2*need - 0.5){
            return 5000000.0;
        }
        
        
        
        return 0.0; // No imminent win detected
    }
    
    // Feature 32: Imminent Loss Detection
    static double calculateImminentLoss(const FastBoard& board, const std::string& player,
                                       const std::string& opponent, int rows, int cols,
                                       const std::vector<int>& score_cols) {
        // Symmetric to imminent win but for opponent - causes search to prioritize defensive replies
        // Count opponent's current scoring pieces
        double original_opponent_score = GameUtils::countWinningPieces(board, opponent, rows, cols, score_cols);
        double opponent_score_stones = original_opponent_score/2;
        int need = score_cols.size();
        // If opponent already has 4+ stones, we've lost
        if (opponent_score_stones >= need) {
            return -10000000.0; // Maximum imminent loss signal
        }
        if(original_opponent_score >= 2*need - 0.5){
            return -5000000.0;
        }
        
        
        
        return 0.0; // No imminent loss detected
    }
    

};


class AdaptiveEvaluator {
private:
    EvaluationWeights weights;
    
    
public:
    AdaptiveEvaluator() = default;
  
    // Simplified evaluation - no features vector needed anymore
    double evaluateBoardSimple(const FastBoard& board, const std::string& player,
                              int rows, int cols, const std::vector<int>& score_cols) {

        
        // Terminal state check
        if (GameUtils::isTerminalState(board, rows, cols, score_cols)) {
            if (GameUtils::isWinningState(board, player, rows, cols, score_cols)) {
                return 1000000.0;
            } else {
                return -1000000.0;
            }
        }

        // Time move generation for both players
        auto movegen_start = std::chrono::high_resolution_clock::now();
        // std::vector<Move> playerMoves = MoveGenerator::generateAllMoves(board, player, rows, cols, score_cols);
        string opponent = GameUtils::getOpponent(player);
        // std::vector<Move> opponent_moves = MoveGenerator::generateAllMoves(board, opponent, rows, cols, score_cols);
        auto movegen_end = std::chrono::high_resolution_clock::now();
        auto movegen_time = std::chrono::duration_cast<std::chrono::microseconds>(movegen_end - movegen_start).count();
        

       

        // return 0;
        // Timing with averaging over 100 calculations
        static std::map<std::string, std::vector<long long>> timing_data;
        static int call_count = 0;
        const int AVERAGING_WINDOW = 100;
        
        call_count++;
        bool should_print = (call_count % AVERAGING_WINDOW == 0);
        
        // Track move generation time
        timing_data["MoveGeneration"].push_back(movegen_time);
        if (timing_data["MoveGeneration"].size() > AVERAGING_WINDOW) {
            timing_data["MoveGeneration"].erase(timing_data["MoveGeneration"].begin());
        }
        
        auto timed_calc = [&](const std::string& name, auto&& func) -> double {
            auto start = std::chrono::high_resolution_clock::now();
            double result = func();
            auto end = std::chrono::high_resolution_clock::now();
            auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
            
            timing_data[name].push_back(duration);
            if (timing_data[name].size() > AVERAGING_WINDOW) {
                timing_data[name].erase(timing_data[name].begin());
            }
            
            return result;
        };
        
        double score = 0.0;

        bool print_flag = false;
        if(print_flag){
        double scoring_piece = FeatureCalculator::calculateScoringPieces(board, player, opponent, rows, cols, score_cols);
        cout<<"Scoring Pieces: "<<scoring_piece<<endl;
        double opponent_scoring_piece = FeatureCalculator::calculateOpponentScoringPiecesNegative(board, player, opponent, rows, cols, score_cols);
        cout<<"Opponent Scoring Pieces: "<<opponent_scoring_piece<<endl;
        double river_connect = FeatureCalculator::calculateRiverConnectivity(board, player, rows, cols,score_cols);
        cout<<"River Connectivity: "<<river_connect<<endl;
                double defense_river_attack_neg = FeatureCalculator::calculateDefenseFromRiverAttackNegative(board,
        player,rows,cols,score_cols);
                cout<<"Defense from River Attack Negative: "<<defense_river_attack_neg<<endl;
            double defense_river_attack = FeatureCalculator::calculateDefenseFromRiverAttack(board, player,
        rows, cols, score_cols);
        
            cout<<"Defense from River Attack: "<<defense_river_attack<<endl;
                        double immediate_threats_score = FeatureCalculator::calculateImmediateAttack(board, player,
                    rows, cols, score_cols);
                    
                        cout<<"Immediate Threats: "<<immediate_threats_score<<endl;
                        double opponent_threats_score = FeatureCalculator::calculateOpponentThreats(board, player,
                    opponent, rows, cols, score_cols);
                        cout<<"Opponent Threats: "<<opponent_threats_score<<endl;
                        double reaching_border_score = FeatureCalculator::calculateReachingBorder(board, player,
                    rows, cols, score_cols);    
                        cout<<"Reaching Border: "<<reaching_border_score<<endl;
                        double reaching_border_neg_score = FeatureCalculator::calculateReachingBorderNegative(board,
                    player, rows, cols, score_cols);
                        cout<<"Reaching Border Negative: "<<reaching_border_neg_score<<endl;
                    // double opponent_trapped_stones_score = FeatureCalculator::calculateOpponentTrappedStones(board
                    //     , player, opponent, rows, cols, score_cols);
                    //     cout<<"Opponent Trapped Stones: "<<opponent_trapped_stones_score<<endl;
        double imminent_win_score = FeatureCalculator::calculateImminentWin(board, player, opponent
            , rows, cols, score_cols);
            cout<<"Imminent Win: "<<imminent_win_score<<endl;
            double imminent_loss_score = FeatureCalculator::calculateImminentLoss(board, player,    
                                opponent, rows, cols, score_cols);
                                cout<<"Imminent Loss: "<<imminent_loss_score<<endl;
            
            double attack_from_behind_score = FeatureCalculator::calculateattackfrombehind(board, player,
                opponent, rows, cols, score_cols);
                cout<<"Attack from Behind: "<<attack_from_behind_score<<endl;
                double attack_from_behind_neg_score = FeatureCalculator::calculateattackfrombehindnegative(board,
                    player, opponent, rows, cols, score_cols);
                    cout<<"Attack from Behind Negative: "<<attack_from_behind_neg_score<<endl;
                                            // double opponent_trapped_stones_score = FeatureCalculator::calculateOpponentTrappedStones(board,
                                            //     player, opponent, rows, cols, score_cols);
                                            //     cout<<"Opponent Trapped Stones: "<<opponent_trapped_stones_score<<endl;
                                            // }
                                            
            double piece_adv = FeatureCalculator::calculatePieceAdvancement(board, player, opponent, rows, cols,score_cols);
            cout<<"Piece Advancement: "<<piece_adv<<endl;
            double opponent_piece_adv = FeatureCalculator::calculatePieceAdvancementNegative(board,player,opponent,rows,cols);
            cout<<"Opponent Piece Advancement: "<<opponent_piece_adv<<endl;
        }

        score += timed_calc("ScoringPieces", [&]() {
            return FeatureCalculator::calculateScoringPieces(board, player, opponent, rows, cols, score_cols) * weights.scoring_pieces;
        });
        
        score += timed_calc("OpponentScoringPiecesNeg", [&]() {
            return FeatureCalculator::calculateOpponentScoringPiecesNegative(board,player,opponent,rows,cols,score_cols)*weights.scoring_pieces_negative;
        });
        
        
        score += timed_calc("RiverConnectivity", [&]() {
            return FeatureCalculator::calculateRiverConnectivity(board, player, rows, cols,score_cols) * weights.river_connectivity;
        });
        
        score += timed_calc("DefenseRiverAttackNeg", [&]() {
            return FeatureCalculator::calculateDefenseFromRiverAttackNegative(board,player,rows,cols,score_cols)*weights.defense_from_river_attack_negative;
        });
        
        score += timed_calc("DefenseRiverAttack", [&]() {
            return FeatureCalculator::calculateDefenseFromRiverAttack(board, player, rows, cols, score_cols) * weights.defense_from_river_attack;
        });
        

        
        score += timed_calc("ImmediateAttack", [&]() {
                return FeatureCalculator::calculateImmediateAttack(board, player, rows, cols, score_cols) * weights.immediate_threats;
            });
                    
        score += timed_calc("OpponentThreats", [&]() {
                return FeatureCalculator::calculateOpponentThreats(board, player, opponent, rows, cols, score_cols) * weights.opponent_threats;
            });
            
        score += timed_calc("ReachingBorder", [&]() {
                return FeatureCalculator::calculateReachingBorder(board, player, rows, cols, score_cols) * weights.reaching_border;
            });
                            
        score += timed_calc("ReachingBorderNeg", [&]() {
                return FeatureCalculator::calculateReachingBorderNegative(board, player, rows, cols, score_cols) * weights.reaching_border_negative;
            });
                                
        // score += timed_calc("OpponentTrappedStones", [&]() {
        //     return FeatureCalculator::calculateOpponentTrappedStones(board, player, opponent, rows, cols, score_cols) * weights.opponent_trapped_stones;
        // });
        
        score += timed_calc("ImminentWin", [&]() {
            return FeatureCalculator::calculateImminentWin(board, player, opponent, rows, cols, score_cols) * weights.imminent_win;
        });
        
        score += timed_calc("ImminentLoss", [&]() {
            return FeatureCalculator::calculateImminentLoss(board, player, opponent, rows, cols, score_cols) * weights.imminent_loss;
        });
        
        
        score += timed_calc("AttackFromBehind", [&]() {
            return FeatureCalculator::calculateattackfrombehind(board, player, opponent, rows, cols, score_cols) * weights.attack_from_behind;
        });
        
        score += timed_calc("AttackFromBehindNeg", [&]() {
            return FeatureCalculator::calculateattackfrombehindnegative(board, player, opponent, rows, cols, score_cols) * weights.attack_from_behind_negative;
        });
        
        score += timed_calc("PieceAdvancement", [&]() {
            return FeatureCalculator::calculatePieceAdvancement(board, player, opponent, rows, cols,score_cols) * weights.piece_advancement;
        });
        
        score += timed_calc("PieceAdvancementNeg", [&]() {
            return FeatureCalculator::calculatePieceAdvancementNegative(board,player,opponent,rows,cols)* weights.piece_advancement_negative;
        });
        // Print averages every 100 evaluations
        if (should_print && verbose) {
            cout << "\n========== Feature Timing Averages (over " << AVERAGING_WINDOW << " calls) ==========" << endl;
            
            // Collect and sort by average time
            std::vector<std::pair<std::string, double>> sorted_timing;
            for (const auto& [name, times] : timing_data) {
                double avg = 0.0;
                for (auto t : times) avg += t;
                avg /= times.size();
                sorted_timing.push_back({name, avg});
            }
            std::sort(sorted_timing.begin(), sorted_timing.end(), 
                     [](const auto& a, const auto& b) { return a.second > b.second; });
            
            double total_time = 0.0;
            for (const auto& [name, avg_time] : sorted_timing) {
                total_time += avg_time;
                cout << std::left << std::setw(30) << name << ": " 
                     << std::right << std::setw(8) << std::fixed << std::setprecision(2) 
                     << avg_time << " μs" << endl;
            }
            cout << std::string(50, '-') << endl;
            cout << std::left << std::setw(30) << "TOTAL" << ": " 
                 << std::right << std::setw(8) << std::fixed << std::setprecision(2) 
                 << total_time << " μs" << endl;
            cout << "========================================================\n" << endl;
        }
        
        // Bound final score to prevent extreme values
        return std::max(-1000000.0, std::min(1000000.0, score));
    }
  
    
    EvaluationWeights& getWeights() { return weights; }
    const EvaluationWeights& getWeights() const { return weights; }
};

// ---- Search Result Structure ----
struct SearchResult {
    Move best_move;
    double score;
    int nodes_searched;
    
    SearchResult() : score(0.0), nodes_searched(0) {}
    SearchResult(Move move, double s, int nodes) 
        : best_move(move), score(s), nodes_searched(nodes) {}
};

// ---- Alpha-Beta Search with Adaptive Evaluation ----
class AlphaBetaSearch {
private:
    AdaptiveEvaluator evaluator;
    std::mt19937 gen;
    std::mt19937_64 zobrist_rng;
    int nodes_searched;
    std::chrono::high_resolution_clock::time_point start_time;
    double time_limit_ms;

    struct TTEntry {
        uint64_t key = 0;
        int16_t depth = -1;
        int8_t flag = 0; // 0=EXACT,1=LOWER,2=UPPER
        double value = 0.0;
        Move best;
        uint32_t age = 0;
    };

    struct Bucket {
        std::array<TTEntry, 4> entries;
        Bucket() {
            for (auto& e : entries) {
                e.depth = -1;
            }
        }
    };

    static constexpr size_t TT_BITS = 15;
    static constexpr size_t TT_SIZE = 1ull << TT_BITS;
    std::vector<Bucket> tt;
    uint32_t tt_generation = 0;

    // Evaluation cache: maps board hash to evaluation score
    std::unordered_map<uint64_t, double> eval_cache;

    // Killer moves and History heuristic
    static constexpr int MAX_PLY = 128;
    std::array<std::array<Move, 2>, MAX_PLY> killer_moves{}; // zero-initialized
    std::unordered_map<uint64_t, int> history_heur;
    std::unordered_map<uint64_t, double> root_order_hint_;
    std::unordered_map<uint64_t, double> prev_root_scores_;
    std::vector<std::pair<uint64_t, double>> current_root_scores_;
    bool collect_root_scores_ = false;

    static inline bool eqMove(const Move& a, const Move& b) {
        return a.action == b.action && a.from == b.from && a.to == b.to && a.pushed_to == b.pushed_to && a.orientation == b.orientation;
    }

    static inline uint64_t moveKey(const Move& m) {
        auto mix = [](uint64_t x){ x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; };
        uint64_t h = 0xcbf29ce484222325ULL;
        auto addv = [&](int v){ h ^= mix((uint64_t)v + 0x9e3779b97f4a7c15ULL + (h<<6) + (h>>2)); };
        int act = (m.action == "move" ? 1 : m.action == "push" ? 2 : m.action == "flip" ? 3 : m.action == "rotate" ? 4 : 0);
        addv(act);
        if (m.from.size()>=2){ addv(m.from[0]); addv(m.from[1]); }
        if (m.to.size()>=2){ addv(m.to[0]); addv(m.to[1]); }
        if (m.pushed_to.size()>=2){ addv(m.pushed_to[0]); addv(m.pushed_to[1]); }
        if (!m.orientation.empty()) addv(m.orientation == "horizontal" ? 1 : 2);
        return h;
    }

    // Zobrist hashing helpers
    static constexpr int OWNER_STATES = 3;
    static constexpr int SIDE_STATES = 3;
    static constexpr int ORI_STATES = 3;
    bool zobrist_ready = false;
    int zobrist_rows = 0;
    int zobrist_cols = 0;
    std::vector<uint64_t> zobrist_table;
    std::array<uint64_t, 2> zobrist_side{};

    uint64_t random64() {
        std::uniform_int_distribution<uint64_t> dist(0, std::numeric_limits<uint64_t>::max());
        return dist(zobrist_rng);
    }

    void ensureZobrist(int rows, int cols) {
        if (zobrist_ready && rows == zobrist_rows && cols == zobrist_cols) {
            return;
        }
        zobrist_rows = rows;
        zobrist_cols = cols;
        zobrist_table.assign(static_cast<size_t>(rows) * cols * OWNER_STATES * SIDE_STATES * ORI_STATES, 0);
        for (auto& z : zobrist_table) {
            z = random64();
        }
        zobrist_side[0] = random64();
        zobrist_side[1] = random64();
        zobrist_ready = true;
        clearTranspositionTable();
    }

    size_t zobristIndex(int r, int c, int owner, int side, int ori) const {
        size_t idx = static_cast<size_t>(r) * zobrist_cols + c;
        idx = idx * OWNER_STATES + owner;
        idx = idx * SIDE_STATES + side;
        idx = idx * ORI_STATES + ori;
        return idx;
    }

    uint64_t cellHash(int r, int c, const Cell& cell) const {
        int side = 0;
        if (cell.side == Side::Stone) side = 1;
        else if (cell.side == Side::River) side = 2;
        if (side == 0) return 0;

        int owner = 0;
        if (cell.owner == Owner::Circle) owner = 1;
        else if (cell.owner == Owner::Square) owner = 2;

        int ori = 0;
        if (cell.orientation == Orientation::Horizontal) ori = 1;
        else if (cell.orientation == Orientation::Vertical) ori = 2;

        size_t idx = zobristIndex(r, c, owner, side, ori);
        return zobrist_table[idx];
    }

    uint64_t hashBoard(const FastBoard& board, int rows, int cols) {
        uint64_t h = 0;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const auto& cell = board[r][c];
                if (cell.empty()) continue;
                h ^= cellHash(r, c, cell);
            }
        }
        return h;
    }

    uint64_t applyHashDelta(uint64_t hash, const UndoRecord& undo, const FastBoard& board) const {
        auto apply_cell = [&](bool has, int r, int c, const Cell& prev) {
            if (!has) return;
            hash ^= cellHash(r, c, prev);
            hash ^= cellHash(r, c, board[r][c]);
        };
        apply_cell(undo.has_from, undo.from_r, undo.from_c, undo.prev_from);
        apply_cell(undo.has_to,   undo.to_r,   undo.to_c,   undo.prev_to);
        apply_cell(undo.has_push, undo.push_r, undo.push_c, undo.prev_push);
        return hash;
    }

    inline int sideIndex(const std::string& side) const {
        return (side == "circle") ? 0 : 1;
    }

    inline uint64_t hashWithSide(uint64_t hash, const std::string& side) const {
        return hash ^ zobrist_side[sideIndex(side)];
    }

    Bucket& bucketFor(uint64_t key) {
        return tt[key & (TT_SIZE - 1)];
    }

    TTEntry* findTTEntry(uint64_t key) {
        Bucket& bucket = bucketFor(key);
        for (auto& entry : bucket.entries) {
            if (entry.depth >= 0 && entry.key == key) {
                return &entry;
            }
        }
        return nullptr;
    }

    void storeTTEntry(uint64_t key, int depth, int flag, double value, const Move& best) {
        Bucket& bucket = bucketFor(key);
        TTEntry* target = nullptr;
        TTEntry* weakest = &bucket.entries[0];
        for (auto& entry : bucket.entries) {
            if (entry.depth < 0) {
                target = &entry;
                break;
            }
            if (entry.depth < weakest->depth ||
                (entry.depth == weakest->depth && entry.age < weakest->age)) {
                weakest = &entry;
            }
        }
        if (!target) target = weakest;
        target->key = key;
        target->depth = static_cast<int16_t>(depth);
        target->flag = static_cast<int8_t>(flag);
        target->value = value;
        target->best = best;
        target->age = tt_generation;
    }

    void clearTranspositionTable() {
        for (auto& bucket : tt) {
            for (auto& entry : bucket.entries) {
                entry.key = 0;
                entry.depth = -1;
                entry.flag = 0;
                entry.value = 0.0;
                entry.best = Move{};
                entry.age = 0;
            }
        }
    }

    // Clear evaluation cache (only needed if weights change, which they don't during gameplay)
    void clearEvaluationCache() {
        eval_cache.clear();
    }

    // Cached evaluation: checks cache first, computes and stores if not found
    // Cache persists across all moves in the game since weights are fixed
    double getCachedEvaluation(const FastBoard& board, const std::string& player,
                              int rows, int cols, const std::vector<int>& score_cols,
                              uint64_t hash) {
        // Check cache first
        uint64_t key = hashWithSide(hash, player);
        auto it = eval_cache.find(key);
        if (it != eval_cache.end()) {
            cache_hit++;
            return it->second;
        }

        // Cache miss: compute evaluation
        double score = evaluator.evaluateBoardSimple(board, player, rows, cols, score_cols);
        cache_miss++;

        // Store in cache
        eval_cache[key] = score;

        return score;
    }
    
public:
    AlphaBetaSearch()
        : gen(std::random_device{}()),
          zobrist_rng(std::random_device{}()),
          nodes_searched(0) {
        tt.resize(TT_SIZE);
    }
    
    SearchResult search(const FastBoard& board, const std::string& player,
                       int depth, double time_limit, const std::vector<int>& score_cols, bool reset_timer = true) {
        if (reset_timer) {
            start_time = std::chrono::high_resolution_clock::now();
            time_limit_ms = time_limit * 1000 * (1.0 - TIME_SAFETY_MARGIN);
        }
        nodes_searched = 0;

        FastBoard working_board = board;
        int rows = working_board.size();
        int cols = working_board[0].size();
        ensureZobrist(rows, cols);
        ++tt_generation;
        // Note: NOT clearing eval_cache - it persists across moves since weights are fixed


        uint64_t root_hash = hashBoard(working_board, rows, cols);
        auto result = negamax(working_board, player, depth,
                              -std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::infinity(),
                              rows, cols, score_cols, 0, root_hash);
        
        
        return SearchResult(result.first, result.second, nodes_searched);
    }
    
    // Root search method that doesn't reset timers - used by iterative deepening
    SearchResult alphaBetaRoot(const FastBoard& board, const std::string& player, int depth, 
                              const std::vector<int>& score_cols, const Move* pv_move = nullptr) {
        nodes_searched = 0;
        FastBoard working_board = board;
        int rows = working_board.size();
        int cols = working_board[0].size();
        ensureZobrist(rows, cols);
        ++tt_generation;

        
        uint64_t root_hash = hashBoard(working_board, rows, cols);
        auto result = negamax(working_board, player, depth,
                              -std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::infinity(),
                              rows, cols, score_cols, 0, root_hash);
        
        return SearchResult(result.first, result.second, nodes_searched);
    }
    
    // Iterative deepening search within time limit
    SearchResult iterativeDeepening(const FastBoard& board, const std::string& player,
                                   int max_depth, double time_limit, const std::vector<int>& score_cols) {

        // === TIMING: Overall search start ===
        auto overall_start = std::chrono::high_resolution_clock::now();
        
        start_time = std::chrono::high_resolution_clock::now();
        time_limit_ms = time_limit * 1000 * (1.0 - TIME_SAFETY_MARGIN);

        SearchResult best_result;
        int completed_depth = 0;
        int total_nodes_all_depths = 0;
        Move pv_move;  // Principal variation move from previous depth
        bool has_pv_move = false;
        double last_score = 0.0;

        // Per-depth budgeting and prediction variables
        std::vector<double> depth_times;
        std::vector<int> depth_nodes;
        const double SAFETY_FACTOR = 1.3;  // Safety margin for next depth prediction
        const double RESERVE_TIME_RATIO = 0.1;  // Reserve 10% of time for clean-up
        double reserve_time = time_limit * RESERVE_TIME_RATIO;

        // Calculate total possible nodes for logging
        FastBoard working_board = board;
        int rows = working_board.size();
        int cols = working_board[0].size();
        
        // === TIMING: Zobrist initialization ===
        auto zobrist_start = std::chrono::high_resolution_clock::now();
        ensureZobrist(rows, cols);
        auto zobrist_end = std::chrono::high_resolution_clock::now();
        auto zobrist_time = std::chrono::duration_cast<std::chrono::microseconds>(zobrist_end - zobrist_start).count();
        
        ++tt_generation;
        // Note: NOT clearing eval_cache - it persists across moves since weights are fixed


        prev_root_scores_.clear();
        root_order_hint_.clear();
        current_root_scores_.clear();
        
        double total_move_gen_time = 0.0;
        double total_negamax_time = 0.0;
        double total_aspiration_overhead = 0.0;
        
        for (int depth = 1; depth <= max_depth; depth++) {
            if (isTimeUp()) break;
            
            auto depth_start = std::chrono::high_resolution_clock::now();
            
            nodes_searched = 0;
            uint64_t root_hash = hashBoard(working_board, rows, cols);
            root_order_hint_ = prev_root_scores_;

            // Aspiration window search around last_score
            double delta = 200.0;
            double alpha = -std::numeric_limits<double>::infinity();
            double beta = std::numeric_limits<double>::infinity();
            if (depth > 1 && has_pv_move) {
                alpha = last_score - delta;
                beta = last_score + delta;
            }

            auto runRootSearch = [&](double search_alpha, double search_beta) {
                current_root_scores_.clear();
                collect_root_scores_ = true;
                
                // === TIMING: Negamax call ===
                auto negamax_start = std::chrono::high_resolution_clock::now();
                auto pair = negamax(working_board, player, depth, search_alpha, search_beta,
                                    rows, cols, score_cols, 0, root_hash);
                auto negamax_end = std::chrono::high_resolution_clock::now();
                total_negamax_time += std::chrono::duration<double>(negamax_end - negamax_start).count();
                
                collect_root_scores_ = false;
                return pair;
            };

            auto result_pair = runRootSearch(alpha, beta);
            // Widen on fail-low/high
            if (result_pair.second <= alpha || result_pair.second >= beta) {
                auto aspiration_start = std::chrono::high_resolution_clock::now();
                result_pair = runRootSearch(-std::numeric_limits<double>::infinity(),
                                            std::numeric_limits<double>::infinity());
                auto aspiration_end = std::chrono::high_resolution_clock::now();
                total_aspiration_overhead += std::chrono::duration<double>(aspiration_end - aspiration_start).count();
            }
            SearchResult result(result_pair.first, result_pair.second, nodes_searched);
            auto depth_end = std::chrono::high_resolution_clock::now();
            
            double depth_time = std::chrono::duration<double>(depth_end - depth_start).count();
            
            if (!isTimeUp()) {
                prev_root_scores_.clear();
                for (const auto& entry : current_root_scores_) {
                    prev_root_scores_[entry.first] = entry.second;
                }
                best_result = result;
                completed_depth = depth;
                total_nodes_all_depths += result.nodes_searched;
                
                // Record depth statistics for predictive budgeting
                depth_times.push_back(depth_time);
                depth_nodes.push_back(result.nodes_searched);
                
                // Track PV move for next depth (PV reuse optimization)
                pv_move = result.best_move;
                has_pv_move = true;
                last_score = result.score;
                
                
                
                // Predictive budgeting: Check if we should attempt next depth
                if (depth < max_depth) {
                    double elapsed_time = std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - start_time).count();
                    double remaining_time = time_limit - elapsed_time - reserve_time;
                    
                    // Predict time for next depth based on branching factor
                    double predicted_next_time = depth_time;
                    if (depth > 1 && depth_nodes.size() >= 2) {
                        // Calculate branching factor from last two depths
                        double branching_factor = static_cast<double>(depth_nodes.back()) / 
                                                std::max(1, depth_nodes[depth_nodes.size()-2]);
                        predicted_next_time = depth_time * branching_factor;
                    } else {
                        // Conservative estimate for first few depths
                        predicted_next_time = depth_time * 3.0;
                    }
                    
                    // Don't start next depth if likely to exceed budget
                    if (predicted_next_time * SAFETY_FACTOR > remaining_time) {
                        
                        break;
                    }
                }
            } else {
    
                break;
            }
        }
        
        // === TIMING: Overall search end and reporting ===
        auto overall_end = std::chrono::high_resolution_clock::now();
        double overall_time = std::chrono::duration<double>(overall_end - overall_start).count();
        
        // Print timing breakdown every move
        if (verbose) {
            cout << "\n========== ITERATIVE DEEPENING TIMING BREAKDOWN ==========" << endl;
            cout << "Zobrist initialization     : " << std::fixed << std::setprecision(2) << (zobrist_time / 1000.0) << " ms" << endl;
            cout << "Total negamax time         : " << std::fixed << std::setprecision(2) << (total_negamax_time * 1000.0) << " ms" << endl;
            cout << "Aspiration re-search time  : " << std::fixed << std::setprecision(2) << (total_aspiration_overhead * 1000.0) << " ms" << endl;
            cout << "Other overhead             : " << std::fixed << std::setprecision(2) << ((overall_time - total_negamax_time - total_aspiration_overhead) * 1000.0) << " ms" << endl;
            cout << std::string(58, '-') << endl;
            cout << "Total search time          : " << std::fixed << std::setprecision(2) << (overall_time * 1000.0) << " ms" << endl;
            cout << "Completed depth            : " << completed_depth << endl;
            cout << "Total nodes searched       : " << total_nodes_all_depths << endl;
            cout << "Nodes per second           : " << std::fixed << std::setprecision(0) << (total_nodes_all_depths / overall_time) << endl;
            cout << "Cache hit rate             : " << std::fixed << std::setprecision(1) << (cache_hit_rate * 100.0) << "%" << endl;
            cout << "=========================================================\n" << endl;
        }
        
        return best_result;
    }
    
private:
    bool isTimeUp() {
        auto current_time = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - start_time).count();
        return elapsed >= time_limit_ms;
    }
    
    // Negamax + PVS with TT
    std::pair<Move, double> negamax(FastBoard& board, const std::string& side_to_move,
                                    int depth, double alpha, double beta,
                                    int rows, int cols, const std::vector<int>& score_cols,
                                    int ply, uint64_t hash) {
        // Track timing for move generation and evaluation (accumulated across all calls)
        static thread_local double total_movegen_time = 0.0;
        static thread_local double total_eval_time = 0.0;
        static thread_local double total_tt_time = 0.0;
        static thread_local double total_move_apply_time = 0.0;
        static thread_local int call_count = 0;
        
        nodes_searched++;
        bool is_root = (ply == 0);
        
        // Reset timing stats at root of each search
        if (is_root && depth > 0) {
            total_movegen_time = 0.0;
            total_eval_time = 0.0;
            total_tt_time = 0.0;
            total_move_apply_time = 0.0;
            call_count = 0;
        }
        call_count++;
        
        double orig_alpha = alpha;
        double orig_beta = beta;

        // Time cutoff
        if (isTimeUp()) {
            auto eval_start = std::chrono::high_resolution_clock::now();
            double score = getCachedEvaluation(board, side_to_move, rows, cols, score_cols, hash);
            auto eval_end = std::chrono::high_resolution_clock::now();
            total_eval_time += std::chrono::duration<double>(eval_end - eval_start).count();
            return {Move{}, score};
        }

        // Terminal or depth cutoff
        if (depth == 0 || GameUtils::isTerminalState(board, rows, cols, score_cols)) {
            auto eval_start = std::chrono::high_resolution_clock::now();
            double score = getCachedEvaluation(board, side_to_move, rows, cols, score_cols, hash);
            auto eval_end = std::chrono::high_resolution_clock::now();
            total_eval_time += std::chrono::duration<double>(eval_end - eval_start).count();
            return {Move{}, score};
        }

        auto tt_start = std::chrono::high_resolution_clock::now();
        uint64_t key = hashWithSide(hash, side_to_move);
        Move tt_move;
        bool have_tt_move = false;
        if (zobrist_ready) {
            if (TTEntry* entry = findTTEntry(key)) {
                if (entry->depth >= depth) {
                    if (entry->flag == 0) {
                        auto tt_end = std::chrono::high_resolution_clock::now();
                        total_tt_time += std::chrono::duration<double>(tt_end - tt_start).count();
                        return {entry->best, entry->value};
                    } else if (entry->flag == 1) {
                        alpha = std::max(alpha, entry->value);
                    } else if (entry->flag == 2) {
                        beta = std::min(beta, entry->value);
                    }
                    if (alpha >= beta) {
                        auto tt_end = std::chrono::high_resolution_clock::now();
                        total_tt_time += std::chrono::duration<double>(tt_end - tt_start).count();
                        return {entry->best, entry->value};
                    }
                }
                tt_move = entry->best;
                have_tt_move = true;
            }
        }
        auto tt_end = std::chrono::high_resolution_clock::now();
        total_tt_time += std::chrono::duration<double>(tt_end - tt_start).count();

        // Move generation with timing
        auto movegen_start = std::chrono::high_resolution_clock::now();
        std::vector<Move> moves = MoveGenerator::generateAllMoves(board, side_to_move, rows, cols, score_cols);
        auto movegen_end = std::chrono::high_resolution_clock::now();
        total_movegen_time += std::chrono::duration<double>(movegen_end - movegen_start).count();
        
        // Null-move pruning (conservative)
        if (depth >= 3) {
            if (!moves.empty()) {
                std::string opp = GameUtils::getOpponent(side_to_move);
                int R = 2;
                double null_eval = -negamax(board, opp, depth - 1 - R, -beta, -beta + 1,
                                            rows, cols, score_cols, ply + 1, hash).second;
                if (null_eval >= beta) {
                    return {Move{}, null_eval};
                }
            }
        }

        // Generate moves
        if (moves.empty()) {
            auto eval_start = std::chrono::high_resolution_clock::now();
            double score = getCachedEvaluation(board, side_to_move, rows, cols, score_cols, hash);
            auto eval_end = std::chrono::high_resolution_clock::now();
            total_eval_time += std::chrono::duration<double>(eval_end - eval_start).count();
            
            // Print timing stats when returning to root
            if (is_root && depth > 0 && verbose) {
                cout << "\n--- Negamax Internal Timing (this search) ---" << endl;
                cout << "Move generation: " << std::fixed << std::setprecision(2) << (total_movegen_time * 1000.0) << " ms" << endl;
                cout << "Evaluation:      " << std::fixed << std::setprecision(2) << (total_eval_time * 1000.0) << " ms" << endl;
                cout << "TT lookups:      " << std::fixed << std::setprecision(2) << (total_tt_time * 1000.0) << " ms" << endl;
                cout << "Move apply/undo: " << std::fixed << std::setprecision(2) << (total_move_apply_time * 1000.0) << " ms" << endl;
                cout << "Negamax calls:   " << call_count << endl;
                cout << "---------------------------------------------\n" << endl;
            }
            
            return {Move{}, score};
        }

        // Order moves
        orderMoves(moves, board, side_to_move, rows, cols, score_cols, have_tt_move ? &tt_move : nullptr, ply);

        Move best_move;
        double best_val = -std::numeric_limits<double>::infinity();
        bool first = true;
        int move_index = 0;
        std::string opponent = GameUtils::getOpponent(side_to_move);

        for (const Move& m : moves) {
            if (isTimeUp()) break;
            
            auto apply_start = std::chrono::high_resolution_clock::now();
            UndoRecord undo;
            if (!MoveApplier::applyMove(board, m, side_to_move, rows, cols, score_cols, &undo)) continue;
            auto apply_end = std::chrono::high_resolution_clock::now();
            total_move_apply_time += std::chrono::duration<double>(apply_end - apply_start).count();

            uint64_t child_hash = applyHashDelta(hash, undo, board);

            double val;
            int target_row = (side_to_move == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
            bool scores_now = (m.action == "move" && m.to.size()>=2 && m.to[0] == target_row) ||
                              (m.action == "push" && m.pushed_to.size()>=2 && m.pushed_to[0] == target_row);
            bool is_quiet = (m.action != "push") && !scores_now;
            int reduction = (depth >= 3 && move_index >= 3 && is_quiet) ? 1 : 0;

            if (first) {
                val = -negamax(board, opponent, depth - 1, -beta, -alpha,
                               rows, cols, score_cols, ply + 1, child_hash).second;
                first = false;
            } else {
                val = -negamax(board, opponent, depth - 1 - reduction, -alpha - 1, -alpha,
                               rows, cols, score_cols, ply + 1, child_hash).second;
                if (val > alpha && val < beta) {
                    val = -negamax(board, opponent, depth - 1, -beta, -alpha,
                                   rows, cols, score_cols, ply + 1, child_hash).second;
                }
            }

            auto undo_start = std::chrono::high_resolution_clock::now();
            MoveApplier::unmake(board, undo);
            auto undo_end = std::chrono::high_resolution_clock::now();
            total_move_apply_time += std::chrono::duration<double>(undo_end - undo_start).count();
            
            if (is_root && collect_root_scores_) {
                current_root_scores_.emplace_back(moveKey(m), val);
            }

            if (val > best_val) {
                best_val = val;
                best_move = m;
            }
            if (val > alpha) {
                alpha = val;
            }
            if (alpha >= beta) {
                if (is_quiet && ply < MAX_PLY) {
                    if (!eqMove(m, killer_moves[ply][0])) {
                        killer_moves[ply][1] = killer_moves[ply][0];
                        killer_moves[ply][0] = m;
                    }
                    history_heur[moveKey(m)] += depth * depth;
                }
                break;
            }
            move_index++;
        }

        int flag = 0;
        if (best_val <= orig_alpha) {
            flag = 2; // UPPER
        } else if (best_val >= orig_beta) {
            flag = 1; // LOWER
        }
        storeTTEntry(key, depth, flag, best_val, best_move);

        // Print timing stats when returning to root
        if (is_root && depth > 0 && verbose) {
            cout << "\n--- Negamax Internal Timing (this search) ---" << endl;
            cout << "Move generation: " << std::fixed << std::setprecision(2) << (total_movegen_time * 1000.0) << " ms" << endl;
            cout << "Evaluation:      " << std::fixed << std::setprecision(2) << (total_eval_time * 1000.0) << " ms" << endl;
            cout << "TT lookups:      " << std::fixed << std::setprecision(2) << (total_tt_time * 1000.0) << " ms" << endl;
            cout << "Move apply/undo: " << std::fixed << std::setprecision(2) << (total_move_apply_time * 1000.0) << " ms" << endl;
            cout << "Negamax calls:   " << call_count << endl;
            cout << "---------------------------------------------\n" << endl;
        }

        return {best_move, best_val};
    }

    // Scored move ordering
    void orderMoves(std::vector<Move>& moves, const FastBoard& board, const std::string& player,
                    int rows, int cols, const std::vector<int>& score_cols, const Move* tt_move,
                    int ply) {
        int target_row = (player == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);
        auto isScoreCol = [&](int x){ return std::find(score_cols.begin(), score_cols.end(), x) != score_cols.end(); };

        struct Scored { 
            int score; 
            Move m; 
            double root_hint; 
            bool has_hint; 
        };
        std::vector<Scored> sm;
        sm.reserve(moves.size());
        for (const auto& m : moves) {
            int s = 0;
            if (tt_move && eqMove(m, *tt_move)) s += 100000;
            // Killer moves
            if (ply < MAX_PLY) {
                if (eqMove(m, killer_moves[ply][0])) s += 40000;
                else if (eqMove(m, killer_moves[ply][1])) s += 30000;
            }
            if (m.action == "push") s += 5000;
            if (m.action == "move") {
                int dy = m.to.size()>=1 ? m.to[0] : -1;
                int dx = m.to.size()>=2 ? m.to[1] : -1;
                if (dy == target_row && dx >= 0 && isScoreCol(dx)) s += 20000;
            }
            if (m.action == "push" && m.pushed_to.size()>=2) {
                int dy = m.pushed_to[0]; int dx = m.pushed_to[1];
                if (dy == target_row && isScoreCol(dx)) s += 25000;
            }
            if (m.action == "flip" && m.from.size()>=2) {
                int fy = m.from[0];
                if (std::abs(fy - target_row) <= 1) s += 3000;
            }
            // History bonus
            uint64_t key = moveKey(m);
            s += history_heur[key];

            double hint_value = 0.0;
            bool has_hint = false;
            if (ply == 0 && !root_order_hint_.empty()) {
                auto it = root_order_hint_.find(key);
                if (it != root_order_hint_.end()) {
                    hint_value = it->second;
                    has_hint = true;
                }
            }

            sm.push_back({s, m, hint_value, has_hint});
        }
        std::stable_sort(sm.begin(), sm.end(), [](const Scored& a, const Scored& b){
            if (a.has_hint && b.has_hint) {
                if (a.root_hint != b.root_hint) return a.root_hint > b.root_hint;
            } else if (a.has_hint != b.has_hint) {
                return a.has_hint;
            }
            return a.score > b.score;
        });
        for (size_t i=0;i<moves.size();++i) moves[i] = sm[i].m;
    }
    
public:
    AdaptiveEvaluator& getEvaluator() { return evaluator; }
    const AdaptiveEvaluator& getEvaluator() const { return evaluator; }
};

// ---- My Agent Configuration ----
struct AgentConfig {
    int max_depth = DEFAULT_SEARCH_DEPTH;
    bool use_iterative_deepening = true;
    double time_percentage = 0.15;  // Use 15% of remaining time
    double max_time_per_move = 8.0; // Maximum seconds per move
    double min_time_per_move = 0.1; // Minimum seconds per move
    bool adaptive_learning = false;  // Enable weight adaptation
    
    void adjustForTimeRemaining(double current_time) {
        // Adaptive time allocation based on remaining time
        if (current_time > 45.0) {
            time_percentage = 0.2;      // Use more time when plenty available
            max_time_per_move = 5.0;
        } else if (current_time > 20.0) {
            time_percentage = 0.15;     // Standard allocation
            max_time_per_move = 3.0;
        } else {
            time_percentage = 0.08;     // Conservative when low on time
            max_time_per_move = 2.0;
        }
    }
};

// ---- My Agent ----
class StudentAgent {
private:
    std::string side;
    AlphaBetaSearch search_engine;
    AgentConfig config;
    std::mt19937 gen;
    int move_number = 0;
    // Cache best move per (side, board) to avoid repeated work on identical positions
    std::map<std::pair<std::string, PyBoard>, Move> board_move_map;
    Move PreviousMove;
    bool end_reached = false;
    bool has_last_move = false;
    Move last_move_;
    // Learning statistics
    std::vector<SearchResult> move_history;
    double last_eval_score = 0.0;
    int MAX_REPETITION = 2;
    std::pair<std::string, PyBoard> last_cache_key_;
    bool last_key_initialized_ = false;
    int same_board_count_ = 0;

    // Board state history for stalemate detection
    std::deque<FastBoard> board_state_history;
    static const int MAX_HISTORY_SIZE = 6;

    // If opponent can win in ONE move from the current state -> return false.
    // Otherwise, score all legal moves and:
    //   - if cached != best, pick BEST
    //   - else pick SECOND-BEST (or BEST if only one move)
    bool compromise_move_generator(const FastBoard& board,
                                   const std::string& player,
                                   int rows, int cols,
                                   const std::vector<int>& score_cols,
                                   const Move& current_cached_move,
                                   Move& out_move) {
        const std::string opponent = GameUtils::getOpponent(player);

        // --- 1) Opponent "mate-in-one" check ---
        {
            std::vector<Move> opp_moves =
                MoveGenerator::generateAllMoves(board, opponent, rows, cols, score_cols);
            for (const auto& m : opp_moves) {
                FastBoard nb = GameUtils::copyBoard(board);
                if (!MoveApplier::applyMove(nb, m, opponent, rows, cols, score_cols)) continue;
                if (GameUtils::isWinningState(nb, opponent, rows, cols, score_cols)) {
                    // Opponent can win next move: don't compromise here.
                    return false;
                }
            }
        }

        // --- 2) Normalize cached move (your map stores Python (x,y) swapped) ---
        auto normalizeToEngine = [](Move m){
            if (m.from.size() >= 2)      std::swap(m.from[0], m.from[1]);
            if (m.to.size()   >= 2)      std::swap(m.to[0],   m.to[1]);
            if (m.pushed_to.size() >= 2) std::swap(m.pushed_to[0], m.pushed_to[1]);
            return m;
        };
        auto movesEqual = [](const Move& a, const Move& b){
            return a.action == b.action &&
                   a.from == b.from &&
                   a.to == b.to &&
                   a.pushed_to == b.pushed_to &&
                   a.orientation == b.orientation;
        };
        Move cached_norm = normalizeToEngine(current_cached_move);

        // --- 3) Score all legal moves from current position ---
        std::vector<Move> moves = MoveGenerator::generateAllMoves(board, player, rows, cols, score_cols);
        if (moves.empty()) return false;

        std::vector<std::pair<double, Move>> scored;
        scored.reserve(moves.size());
        for (const auto& m : moves) {
            FastBoard nb = GameUtils::copyBoard(board);
            if (!MoveApplier::applyMove(nb, m, player, rows, cols, score_cols)) continue;
            double s = search_engine.getEvaluator().evaluateBoardSimple(nb, player, rows, cols, score_cols);
            scored.emplace_back(s, m);
        }
        if (scored.empty()) return false;

        std::sort(scored.begin(), scored.end(),
                  [](const auto& a, const auto& b){ return a.first > b.first; });

        const Move& best = scored[0].second;
        Move chosen = best;
        if (movesEqual(cached_norm, best)) {
            // Randomly select 2nd, 3rd, or 4th best move with probabilities 0.5, 0.3, 0.2
            if (scored.size() >= 2) {
                std::uniform_real_distribution<double> dist(0.0, 1.0);
                double rand_val = dist(gen);
                
                if (rand_val < 0.5 && scored.size() >= 2) {
                    chosen = scored[1].second; // 2nd best (50% probability)
                } else if (rand_val < 0.8 && scored.size() >= 3) {
                    chosen = scored[2].second; // 3rd best (30% probability)
                } else if (scored.size() >= 4) {
                    chosen = scored[3].second; // 4th best (20% probability)
                } else if (scored.size() >= 3) {
                    chosen = scored[2].second; // fallback to 3rd if 4th not available
                } else {
                    chosen = scored[1].second; // fallback to 2nd if 3rd not available
                }
            }
            // else: only one legal move; keep best
        }

        out_move = chosen;  // (caller will swap back for Python order)
        return true;
    }

    // Helper function to check if a board state exists in history
    bool isBoardInHistory(const FastBoard& board) const {
        for (const auto& historical_board : board_state_history) {
            if (boardsEqual(board, historical_board)) {
                return true;
            }
        }
        return false;
    }

    // Helper function to compare two boards for equality
    bool boardsEqual(const FastBoard& board1, const FastBoard& board2) const {
        if (board1.size() != board2.size()) return false;
        for (size_t r = 0; r < board1.size(); ++r) {
            if (board1[r].size() != board2[r].size()) return false;
            for (size_t c = 0; c < board1[r].size(); ++c) {
                const auto& cell1 = board1[r][c];
                const auto& cell2 = board2[r][c];
                if (cell1.owner != cell2.owner ||
                    cell1.side != cell2.side ||
                    cell1.orientation != cell2.orientation) {
                    return false;
                }
            }
        }
        return true;
    }

public:
    explicit StudentAgent(std::string player_side) 
        : side(std::move(player_side)), gen(std::random_device{}()) {
        
        // Load previously learned weights if available
        // bool weights_loaded = search_engine.getEvaluator().getWeights().loadWeights();
        
    }

    Move choose(const PyBoard& board, 
                int rows, int cols, const std::vector<int>& score_cols, 
                float current_player_time, float opponent_time) {
        
        //print weight of any one feature
        
        // FastBoard new_board = board_io::load_board_from_ascii_grid<Cell>("board_layout.txt");
        // double score = search_engine.getEvaluator().evaluateBoardSimple(new_board, "circle", 13, 12, score_cols);
        // cout<<score;
        // exit(1);

        FastBoard fast_board = convertToFastBoard(board);
        
        if(move_number < 0){
            Move opening_move = getOpeningBookMove(fast_board, side, move_number);
            move_number++;
            if (opening_move.from.size() >= 2) std::swap(opening_move.from[0], opening_move.from[1]);
            if (opening_move.to.size() >= 2) std::swap(opening_move.to[0], opening_move.to[1]);
            if (opening_move.pushed_to.size() >= 2) std::swap(opening_move.pushed_to[0], opening_move.pushed_to[1]);

            return opening_move;
        }

        auto cache_key = std::make_pair(side, board);
        if (!last_key_initialized_) {
            last_cache_key_ = cache_key;
            last_key_initialized_ = true;
            same_board_count_ = 1;
        } else {
            if (cache_key == last_cache_key_) {
                same_board_count_ += 1;
            } else {
                last_cache_key_ = cache_key;
                same_board_count_ = 1;
            }
        }

        // If we have a cached move for this position...
        auto it_cached = board_move_map.find(cache_key);
        if (it_cached != board_move_map.end()) {
            // Check for stalemate with cached move first
            FastBoard temp_board = GameUtils::copyBoard(fast_board);
            Move cached_move_check = it_cached->second;

            // Swap to engine format for checking
            if (cached_move_check.from.size() >= 2) std::swap(cached_move_check.from[0], cached_move_check.from[1]);
            if (cached_move_check.to.size() >= 2) std::swap(cached_move_check.to[0], cached_move_check.to[1]);
            if (cached_move_check.pushed_to.size() >= 2) std::swap(cached_move_check.pushed_to[0], cached_move_check.pushed_to[1]);

            bool cached_causes_stalemate = false;
            if (MoveApplier::applyMove(temp_board, cached_move_check, side, rows, cols, score_cols)) {
                cached_causes_stalemate = isBoardInHistory(temp_board);
            }

            // If we've seen this exact board many times consecutively or stalemate detected,
            // try to break the loop via "compromise".
            if (same_board_count_ >= MAX_REPETITION || cached_causes_stalemate) {
                Move compromise;
                if (compromise_move_generator(fast_board, side, rows, cols, score_cols, it_cached->second, compromise)) {
                    // Apply compromise move to get the actual resulting state
                    FastBoard compromise_board = GameUtils::copyBoard(fast_board);
                    if (MoveApplier::applyMove(compromise_board, compromise, side, rows, cols, score_cols)) {
                        // Add compromise board to history
                        board_state_history.push_back(compromise_board);
                        if (board_state_history.size() > MAX_HISTORY_SIZE) {
                            board_state_history.pop_front();
                        }
                    }

                    // Store & return the compromise move (swap to Python ordering)
                    if (compromise.from.size() >= 2) std::swap(compromise.from[0], compromise.from[1]);
                    if (compromise.to.size() >= 2) std::swap(compromise.to[0], compromise.to[1]);
                    if (compromise.pushed_to.size() >= 2) std::swap(compromise.pushed_to[0], compromise.pushed_to[1]);

                    board_move_map[cache_key] = compromise;  // overwrite cache to avoid re-looping
                    same_board_count_ = 0;                    // reset repetition tracker
                    return compromise;
                }
                // else: do nothing (opponent can already win); fall back to cached move below.
            }

            // Normal fast path: use the cached move as-is
            // Also update history if no stalemate
            if (!cached_causes_stalemate) {
                // temp_board already has the move applied from the stalemate check
                board_state_history.push_back(temp_board);
                if (board_state_history.size() > MAX_HISTORY_SIZE) {
                    board_state_history.pop_front();
                }
            }

            return it_cached->second;
        }

        move_number++;
        Move last_move;
        static auto start_time = std::chrono::high_resolution_clock::now();
        if(current_player_time < 0.5 && !end_reached){
            Move checker = MoveGenerator::end_move_generator(fast_board, side, rows, cols, score_cols);
            if (checker.from.size() >= 2) std::swap(checker.from[0], checker.from[1]);
            if (checker.to.size() >= 2) std::swap(checker.to[0], checker.to[1]);
            if (checker.pushed_to.size() >= 2) std::swap(checker.pushed_to[0], checker.pushed_to[1]);
            last_move = Move("rotate", checker.from, checker.to);
            last_move_ = last_move;
            has_last_move = true;
            end_reached = true;
            return checker;
        }
        if(end_reached){
            if (has_last_move) return last_move_;
            return Move("move", {0, 0}, {0, 0});
        }
        // int my_score_row = (side == "circle") ? GameUtils::topScoreRow() : GameUtils::bottomScoreRow(rows);

        // Adjust configuration based on time remaining
        config.adjustForTimeRemaining(static_cast<double>(current_player_time));
        
        // Calculate base time to use for this move
        double base_time = std::min(config.max_time_per_move, 
                                   static_cast<double>(current_player_time) * config.time_percentage);
        base_time = std::max(base_time, config.min_time_per_move);
        
        
        
        SearchResult result;
        
        // Use iterative deepening or fixed depth search
        if (config.use_iterative_deepening) {
            result = search_engine.iterativeDeepening(fast_board, side, config.max_depth, base_time, score_cols);
        } else {
            result = search_engine.search(fast_board, side, config.max_depth, base_time, score_cols);
        }
        

        // Adaptive learning: update weights based on search results
        if (config.adaptive_learning && !move_history.empty()) {
            updateWeights(result, fast_board, side, rows, cols, score_cols);
        }
        
        // Store result for future learning
        
        
        // Fallback to random move if search fails

        if (result.best_move.action.empty()) {
            std::vector<Move> moves = MoveGenerator::generateAllMoves(fast_board, side, rows, cols, score_cols);
            if (!moves.empty()) {
                std::uniform_int_distribution<> dist(0, moves.size() - 1);
                Move emergency_move = moves[dist(gen)];
                // Safe coordinate swapping with proper bounds checking
                if (emergency_move.from.size() >= 2) std::swap(emergency_move.from[0], emergency_move.from[1]);
                if (emergency_move.to.size() >= 2) std::swap(emergency_move.to[0], emergency_move.to[1]);
                if (emergency_move.pushed_to.size() >= 2) std::swap(emergency_move.pushed_to[0], emergency_move.pushed_to[1]);
                return emergency_move;
            }
            return Move("move", {0, 0}, {0, 0}); // Emergency fallback
        }
        

       
        // Save current weights after each move (for incremental learning)

        
        // Safe coordinate swapping with proper bounds checking
        if (result.best_move.from.size() >= 2) std::swap(result.best_move.from[0], result.best_move.from[1]);
        if (result.best_move.to.size() >= 2) std::swap(result.best_move.to[0], result.best_move.to[1]);
        if (result.best_move.pushed_to.size() >= 2) std::swap(result.best_move.pushed_to[0], result.best_move.pushed_to[1]);

        board_move_map[cache_key] = result.best_move;

        // Check for stalemate: apply the move and see if resulting state is in history
        FastBoard temp_board = GameUtils::copyBoard(fast_board);
        Move temp_move = result.best_move;

        // Need to swap coordinates back to engine format for applying the move
        if (temp_move.from.size() >= 2) std::swap(temp_move.from[0], temp_move.from[1]);
        if (temp_move.to.size() >= 2) std::swap(temp_move.to[0], temp_move.to[1]);
        if (temp_move.pushed_to.size() >= 2) std::swap(temp_move.pushed_to[0], temp_move.pushed_to[1]);

        if (MoveApplier::applyMove(temp_board, temp_move, side, rows, cols, score_cols)) {
            // Check if this resulting state is in our history
            if (isBoardInHistory(temp_board)) {
                // Stalemate detected! Use compromise move
                Move compromise;
                // Swap back to engine format for compromise generation
                Move current_move = result.best_move;
                if (current_move.from.size() >= 2) std::swap(current_move.from[0], current_move.from[1]);
                if (current_move.to.size() >= 2) std::swap(current_move.to[0], current_move.to[1]);
                if (current_move.pushed_to.size() >= 2) std::swap(current_move.pushed_to[0], current_move.pushed_to[1]);

                if (compromise_move_generator(fast_board, side, rows, cols, score_cols, current_move, compromise)) {
                    // Apply compromise move to get the actual resulting state
                    FastBoard compromise_board = GameUtils::copyBoard(fast_board);
                    if (MoveApplier::applyMove(compromise_board, compromise, side, rows, cols, score_cols)) {
                        // Add compromise board to history
                        board_state_history.push_back(compromise_board);
                        if (board_state_history.size() > MAX_HISTORY_SIZE) {
                            board_state_history.pop_front();
                        }
                    }

                    // Swap compromise move to Python format and return
                    if (compromise.from.size() >= 2) std::swap(compromise.from[0], compromise.from[1]);
                    if (compromise.to.size() >= 2) std::swap(compromise.to[0], compromise.to[1]);
                    if (compromise.pushed_to.size() >= 2) std::swap(compromise.pushed_to[0], compromise.pushed_to[1]);

                    board_move_map[cache_key] = compromise;
                    return compromise;
                }
            }

            // No stalemate or compromise failed, add normal move result to history
            board_state_history.push_back(temp_board);
            if (board_state_history.size() > MAX_HISTORY_SIZE) {
                board_state_history.pop_front();
            }
        }

        cache_hit_rate = cache_hit * 1.0 / (cache_hit + cache_miss + 1e-9)*100;
        if (verbose) {
            std::cout<<std::fixed<<std::setprecision(2)<<"Cache hits: "<<cache_hit<<", Cache misses: "<<cache_miss<<", Hit rate: "<<cache_hit_rate<<"%"<<std::endl;
        }
        // cout<<"hi"<<endl;
        return result.best_move;
    }
    
    // Configuration methods for easy customization
    void setMaxDepth(int depth) { config.max_depth = depth; }
    void setTimePercentage(double percentage) { config.time_percentage = percentage; }
    void setMaxTimePerMove(double seconds) { config.max_time_per_move = seconds; }
    void enableIterativeDeepening(bool enable) { config.use_iterative_deepening = enable; }
    void enableAdaptiveLearning(bool enable) { config.adaptive_learning = enable; }
    
    
    const AgentConfig& getConfig() const { return config; }

private:
    // Opening book move selector
    Move getOpeningBookMove(const FastBoard& board, const std::string& side,
                              int move_number) {
        int rows = board.size();
        int cols = board[0].size();  
        if(cols==12){               
            if(side == "circle"){
                if(move_number == 0){
                    return Move{"push", {rows-4, 7}, {rows-4, 8}, {rows-4,9}, ""};
                }else if(move_number == 1){
                    return Move{"push", {rows-4, 4}, {rows-4, 3}, {rows-4,2}, ""};
                }else if(move_number == 2){
                    return Move{"flip", {rows-4, 2}, {rows-4, 2}, {}, "vertical"};
                }else if(move_number == 3){
                   return Move{"flip", {rows-4, 9}, {rows-4, 9}, {}, "vertical"};
                }
            }else{
                if(move_number == 0){
                    return Move{"push", {3, 7}, {3, 8}, {3,9}, ""};
                }else if(move_number == 1){
                    return Move{"push", {3, 4}, {3, 3}, {3,2}, ""};
                }else if(move_number == 2){
                    return Move{"flip", {3, 2}, {3, 2}, {}, "vertical"};
                }else if(move_number == 3){
                   return Move{"flip", {3, 9}, {3, 9}, {}, "vertical"};
                }
            }
        }
        return Move(); // Return empty move if no book move found
    }

    void updateWeights(const SearchResult& current_result, 
                      const FastBoard& board,
                      const std::string& player, int rows, int cols, const std::vector<int>& score_cols) {
        // Simple adaptive learning: adjust weights based on score improvement
        double score_delta = current_result.score - last_eval_score;
        
        // Additional safety: bound the score delta to prevent extreme learning steps
        score_delta = std::max(-1000.0, std::min(1000.0, score_delta));

        
        // Update weights using direct feature calculations instead of stored features vector
        // search_engine.getEvaluator().updateWeights(score_delta, board, player, rows, cols, score_cols);
        
        last_eval_score = current_result.score;
    }
};

// ---- PyBind11 bindings ----
PYBIND11_MODULE(student_agent_module, m) {
    py::class_<Move>(m, "Move")
        .def_readonly("action", &Move::action)
        .def_readonly("from_pos", &Move::from)
        .def_readonly("to_pos", &Move::to)
        .def_readonly("pushed_to", &Move::pushed_to)
        .def_readonly("orientation", &Move::orientation);

    py::class_<StudentAgent>(m, "StudentAgent")
        .def(py::init<std::string>())
        .def("choose", &StudentAgent::choose)
        .def("setMaxDepth", &StudentAgent::setMaxDepth)
        .def("setTimePercentage", &StudentAgent::setTimePercentage)
        .def("setMaxTimePerMove", &StudentAgent::setMaxTimePerMove)
        .def("enableIterativeDeepening", &StudentAgent::enableIterativeDeepening)
        .def("enableAdaptiveLearning", &StudentAgent::enableAdaptiveLearning);
}
